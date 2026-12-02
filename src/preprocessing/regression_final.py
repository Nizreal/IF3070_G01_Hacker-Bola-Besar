"""Fitur yang digunakan untuk menilai satu pemain, tanpa membaca label."""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing.clean import clean_bola

# Urutan tetap ini juga berlaku bila kolom CSV training diacak.
SKILL_COLUMNS = [
    "umpan_silang",
    "penyelesaian",
    "akurasi_sundulan",
    "umpan_pendek",
    "tendangan_voli",
    "skill_dribel",
    "lengkung_bola",
    "akurasi_tendangan_bebas",
    "umpan_panjang",
    "kontrol_bola",
    "akselerasi",
    "kecepatan_sprint",
    "kelincahan",
    "reaksi",
    "keseimbangan",
    "kekuatan_tembakan",
    "lompatan",
    "stamina",
    "kekuatan",
    "tembakan_jarak_jauh",
    "agresivitas",
    "intersepsi",
    "posisi_mental",
    "visi",
    "penalti",
    "ketenangan",
    "kesadaran_menjaga",
    "tekel_berdiri",
    "tekel_meluncur",
    "kiper_menyelam",
    "kiper_menangkap",
    "kiper_menendang",
    "kiper_posisi",
    "kiper_refleks",
]
CATEGORIES = ["posisi_utama", "kaki_dominan", "tipe_badan"]
INPUT_COLUMNS = [
    "potensi",
    "nilai_pasar",
    "gaji",
    "usia",
    "tinggi_cm",
    "berat_kg",
    "level_liga",
    "kaki_lemah",
    "gerakan_skill",
    "reputasi_internasional",
    "klausul_pelepasan",
    *SKILL_COLUMNS,
    *CATEGORIES,
]


SKILLS = {
    "serang": ["penyelesaian", "posisi_mental", "kekuatan_tembakan", "akurasi_sundulan"],
    "teknik": ["kontrol_bola", "skill_dribel", "kelincahan", "akselerasi"],
    "umpan": ["umpan_pendek", "umpan_panjang", "visi", "umpan_silang"],
    "bertahan": ["intersepsi", "kesadaran_menjaga", "tekel_berdiri", "tekel_meluncur"],
    "fisik": ["stamina", "kekuatan", "kecepatan_sprint", "lompatan"],
    "kiper": [
        "kiper_menyelam",
        "kiper_menangkap",
        "kiper_menendang",
        "kiper_posisi",
        "kiper_refleks",
    ],
}

RELATED_SKILLS = {
    "akselerasi": ["kecepatan_sprint", "kelincahan", "keseimbangan", "kekuatan"],
    "kiper_posisi": ["kiper_menyelam", "kiper_menangkap", "kiper_menendang", "reaksi"],
    "kiper_refleks": ["kiper_menyelam", "kiper_menangkap", "kiper_menendang", "reaksi"],
}


def learn_skill_proxies(train):
    # Hubungan antar-skill kiper berbeda dari pemain lapangan. Rating tidak dibaca.
    stats = {}
    for col, related in RELATED_SKILLS.items():
        for keeper in (False, True):
            rows = train.kiper_menangkap.gt(40).eq(keeper)
            sample = train.loc[rows, [*related, col]].dropna()
            if len(sample) < 20:
                continue
            # Tambahan identitas menstabilkan bobot jika atribut saling berkorelasi.
            cov = sample.cov()
            weights = np.linalg.solve(
                cov.loc[related, related] + np.eye(len(related)), cov.loc[related, col]
            )
            stats[col, keeper] = sample[related].mean(), sample[col].mean(), weights
    return stats


def fill_from_proxies(raw, stats):
    X = raw.copy()
    for (col, keeper), (center, average, weights) in stats.items():
        missing = X[col].isna() & X.kiper_menangkap.gt(40).eq(keeper)
        if missing.any():
            X.loc[missing, col] = (X.loc[missing, center.index] - center) @ weights + average
    return X


def prepare_player(raw):
    if not raw.columns.is_unique or set(raw.columns) != set(INPUT_COLUMNS):
        raise ValueError("Periksa nama 48 kolom fitur pemain")
    X = clean_bola(raw.loc[:, INPUT_COLUMNS])
    keeper = X[SKILLS["kiper"]].mean(axis=1)
    for col in ("kiper_posisi", "kiper_refleks"):
        X[col] = X[col].fillna(keeper)
    X["akselerasi"] = X.akselerasi.fillna(X.kecepatan_sprint)
    return X


def position_family(X):
    # Bek kiri dan kanan menjalankan tugas serupa; gabungkan agar bobot lebih stabil.
    return X.posisi_utama.str.replace(r"(Kiri|Kanan)$", "Sisi", regex=True)


def skill_profiles(X):
    return pd.DataFrame({name: X[cols].mean(axis=1) for name, cols in SKILLS.items()})


def profile_shape(X):
    profiles = skill_profiles(X)
    for col in [
        "akselerasi",
        "akurasi_sundulan",
        "umpan_silang",
        "penyelesaian",
        "tekel_berdiri",
        "visi",
        "kontrol_bola",
        "kekuatan",
        "stamina",
        "umpan_panjang",
    ]:
        profiles[col] = X[col].fillna(profiles["fisik"])
    return profiles.sub(profiles.mean(axis=1), axis=0)


def fit_profiles(X):
    # Bentuk profil mengukur keunggulan relatif, sehingga pemain muda juga bisa dibandingkan.
    shapes = profile_shape(X)
    grouped = shapes.groupby(position_family(X))
    centers = grouped.mean()
    metric = {}
    for role, players in grouped:
        covariance = players.cov().fillna(0).to_numpy() + 4 * np.eye(shapes.shape[1])
        offset = np.linalg.slogdet(covariance)[1] - 2 * np.log(len(players) / len(X))
        metric[role] = np.linalg.inv(covariance), offset
    return centers, metric


def detailed_skills(X, scores, centers, metric):
    # Jika satu atribut kosong, gunakan skor profil utama keluarga posisi itu.
    fallback_profile = {
        "Bek Tengah": "bertahan",
        "Bek Sisi": "bertahan",
        "Gelandang Bertahan": "bertahan",
        "Gelandang Tengah": "umpan",
        "Gelandang Serang": "umpan",
        "Gelandang Sisi": "umpan",
        "Penyerang Sayap Sisi": "teknik",
        "Penyerang Tengah": "serang",
        "Kiper": "kiper",
    }
    pos = position_family(X)
    # Bandingkan bentuk profil, terlepas dari tinggi-rendahnya kemampuan rata-rata.
    shapes = profile_shape(X)
    # Urutan keluarga mengikuti kolom profil V5 saat bobot dinormalisasi.
    distances = pd.DataFrame(
        index=X.index,
        columns=[role for role in fallback_profile if role in centers.index],
        dtype=float,
    )
    for group, (precision, offset) in metric.items():
        delta = (shapes - centers.loc[group]).to_numpy()
        distances[group] = ((delta @ precision) * delta).sum(axis=1) + offset
    # Untuk posisi kosong, ubah jarak menjadi bobot yang berjumlah satu.
    similarity = np.exp(-distances.sub(distances.min(axis=1), axis=0) / 2)
    similarity = similarity.div(similarity.sum(axis=1), axis=0)
    extra = {}
    for group, profile in fallback_profile.items():
        weight = pos.eq(group).fillna(False).astype(float)
        if group in similarity:
            weight = weight.where(pos.notna(), similarity[group])
        for col in SKILL_COLUMNS:
            extra[f"peran_{group}_{col}"] = weight * (X[col].fillna(scores[profile]) - 60)
    return extra


def price_groups(X):
    # Kelompok usia tiga tahunan dan tingkat liga mendekati kondisi kontrak.
    return (X.usia // 3).astype(str) + "_" + X.level_liga.round().fillna(0).astype(str)


def financial_features(X, ratio, knots):
    market = X.nilai_pasar.where(X.nilai_pasar > 0)
    clause = X.klausul_pelepasan.where(X.klausul_pelepasan > 0)
    price = np.log(market.fillna(clause / ratio))
    present = price.notna()
    price = (price - 14).fillna(0)
    # Pusatkan harga, usia, dan potensi sebelum membentuk interaksi.
    age, potential = X.usia - 25, X.potensi - 65
    out = {
        "ada_harga": present.astype(float),
        "harga": price,
        "hanya_klausul": (market.isna() & clause.notna()).astype(float),
        "log_gaji": np.log1p(X.gaji),
        "usia_dengan_harga": age * present,
        "potensi_dengan_harga": potential * present,
        "usia_harga": age * price,
        "potensi_harga": potential * price,
        "usia_potensi": age * potential,
        "rasio_klausul": (np.log(clause / market) - np.log(ratio)).fillna(0),
    }
    # Setelah tiap kuantil harga, kemiringan hubungan dengan rating boleh berubah.
    for i, knot in enumerate(knots - 14):
        hinge = (price - knot).clip(lower=0) * present
        out[f"h{i}"] = hinge
        out[f"h{i}_usia"] = hinge * age
        out[f"h{i}_potensi"] = hinge * potential
    for knot in [19, 22, 25, 28, 31, 34]:
        older = (X.usia - knot).clip(lower=0)
        out[f"umur_{knot}"] = older * present
        out[f"umur_{knot}_harga"] = older * price
        out[f"umur_{knot}_potensi"] = older * potential * present
    return out


def evidence_features(X, ratio):
    # Ringkasan kemampuan ditentukan dari atribut pemain, tanpa melatih prediktor rating kedua.
    labels = position_family(X)
    anchors = {
        "Bek Tengah": ["kesadaran_menjaga", "tekel_berdiri", "intersepsi", "akurasi_sundulan"],
        "Bek Sisi": ["tekel_berdiri", "tekel_meluncur", "umpan_silang", "intersepsi"],
        "Gelandang Bertahan": ["intersepsi", "umpan_pendek", "tekel_berdiri", "kontrol_bola"],
        "Gelandang Tengah": ["umpan_pendek", "umpan_panjang", "kontrol_bola", "visi"],
        "Gelandang Serang": ["visi", "kontrol_bola", "umpan_pendek", "skill_dribel"],
        "Gelandang Sisi": ["umpan_silang", "skill_dribel", "umpan_pendek", "kontrol_bola"],
        "Penyerang Sayap Sisi": ["skill_dribel", "kontrol_bola", "akselerasi", "umpan_silang"],
        "Penyerang Tengah": [
            "penyelesaian",
            "posisi_mental",
            "kekuatan_tembakan",
            "akurasi_sundulan",
        ],
        "Kiper": SKILLS["kiper"],
    }
    role_scores = pd.DataFrame({k: X[v].mean(axis=1) for k, v in anchors.items()})
    skill = role_scores.max(axis=1)
    for group in role_scores:
        skill = skill.where(labels.ne(group).fillna(True), role_scores[group])
    market = X.nilai_pasar.where(X.nilai_pasar.gt(0))
    price = np.log(market.fillna(X.klausul_pelepasan / ratio))
    # Selisih ini membandingkan potensi dan harga dengan kemampuan sesuai peran.
    potential_gap = X.potensi - skill
    price_gap = (price - 14) * 6 + 65 - skill
    out = {"potensi_minus_skill": potential_gap, "harga_minus_skill": price_gap.fillna(0)}
    for knot in [-6, -2, 2, 6, 10]:
        pot = (potential_gap - knot).clip(lower=0)
        val = (price_gap - knot).clip(lower=0).fillna(0)
        out[f"pot_skill_{knot}"] = pot
        out[f"pot_skill_usia_{knot}"] = pot * (X.usia - 25)
        out[f"harga_skill_{knot}"] = val
        out[f"harga_skill_usia_{knot}"] = val * (X.usia - 25)
    for name, mask in {
        "harga_kosong": price.isna(),
        "pos_kosong": labels.isna(),
        "harga_klausul": market.isna(),
        "kiper": labels.eq("Kiper").fillna(False),
    }.items():
        out[name + "_skill"] = mask * (skill - 65)
        out[name + "_gap"] = mask * potential_gap
        out[name + "_beda_harga"] = mask * price_gap.fillna(0)
    return out


def availability_features(X, scores, clause_is_source):
    extra = {}
    # Bila posisi kosong, informasi harga dapat menyumbang lebih banyak.
    unknown = X.posisi_utama.isna()
    price = np.log(X.nilai_pasar.where(X.nilai_pasar.gt(0), X.klausul_pelepasan / 2))
    for label, mask in {
        "posisi": unknown,
        "harga": price.isna(),
        "klausul": clause_is_source,
    }.items():
        extra[label + "_umur"] = mask * (X.usia - 25)
        extra[label + "_pot"] = mask * (X.potensi - 65)
        extra[label + "_reaksi"] = mask * (X.reaksi - 65)
        extra[label + "_log"] = mask * (price - 14).fillna(0)
        extra[label + "_umur_pot"] = mask * (X.usia - 25) * (X.potensi - 65)
        for name, score in scores.items():
            extra[label + "_profil_" + name] = mask * (score - 60)
    return extra


def smoothed_price_totals(ages, potentials, log_prices):
    counts = np.zeros((56, 101))
    sums = np.zeros_like(counts)
    np.add.at(counts, (ages, potentials), 1)
    np.add.at(sums, (ages, potentials), log_prices)
    # Sel usia dan potensi yang berdekatan ikut menyumbang agar tabel lebih stabil.
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html
    return [gaussian_filter(v, (1.2, 1.4), mode="constant") for v in (counts, sums)]


def learn_price_tables(train):
    train = train.loc[train.nilai_pasar.gt(0) & train.usia.notna() & train.potensi.notna()]
    ages = train.usia.to_numpy(dtype=int).clip(0, 55)
    potentials = train.potensi.to_numpy(dtype=int).clip(0, 100)
    log_prices = np.log(train.nilai_pasar).to_numpy()

    counts, sums = smoothed_price_totals(ages, potentials, log_prices)
    fallback = log_prices.mean() if len(train) else 14.0
    common = (sums + 0.001 * fallback) / (counts + 0.001)
    tables = {"semua": common}
    roles = position_family(train)
    for role in roles.dropna().unique():
        mask = roles.eq(role).fillna(False).to_numpy()
        counts, sums = smoothed_price_totals(ages[mask], potentials[mask], log_prices[mask])
        tables[role] = (sums + 1.5 * common) / (counts + 1.5)
    return tables


def expected_log_price(tables, X):
    age = X.usia.fillna(25).to_numpy(dtype=int).clip(0, 55)
    potential = X.potensi.fillna(65).to_numpy(dtype=int).clip(0, 100)
    expected = tables["semua"][age, potential]
    roles = position_family(X)
    for role, table in tables.items():
        mask = roles.eq(role).fillna(False).to_numpy()
        expected[mask] = table[age[mask], potential[mask]]
    return pd.Series(expected, index=X.index)


def market_premium(X, reference):
    market = X.nilai_pasar.where(X.nilai_pasar.gt(0))
    # Selisih log menunjukkan seberapa mahal pemain dibanding pemain serupa.
    delta = (np.log(market) - reference).fillna(0).clip(-3, 3)
    out = {"harga_relatif": delta}
    for center in [19, 23, 27, 31, 35]:
        age_weight = (1 - abs(X.usia - center) / 4).clip(lower=0)
        out[f"premi_{center}"] = age_weight * delta
        out[f"jenuh_{center}"] = age_weight * np.tanh(delta / 0.18)
    return pd.DataFrame(out, index=X.index)


class PlayerPreprocessor(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        # API sklearn menerima y, tetapi seluruh statistik di sini hanya memakai X.
        self.proxies_ = learn_skill_proxies(X)
        X = fill_from_proxies(X, self.proxies_)
        players = prepare_player(X)
        self.centers_, self.metric_ = fit_profiles(players)
        market = players.nilai_pasar.where(players.nilai_pasar.gt(0))
        clause = players.klausul_pelepasan.where(players.klausul_pelepasan.gt(0))
        ratio = clause / market
        groups = ratio.groupby(price_groups(players)).agg(["median", "count"])
        # Untuk kelompok kecil, rasio global lebih stabil daripada median kelompok.
        self.ratio_ = groups.loc[groups["count"].ge(20), "median"]
        self.global_ratio_ = ratio.median() if ratio.notna().any() else 2.0
        price = market.fillna(clause / self.price_ratio(players))
        self.knots_ = np.log(price).quantile([0.05, 0.2, 0.4, 0.6, 0.8, 0.95]).fillna(14).to_numpy()

        numeric = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
        )
        category = make_pipeline(
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        )
        self.encoder_ = ColumnTransformer(
            [
                ("angka", numeric, make_column_selector(dtype_include=np.number)),
                ("kategori", category, make_column_selector(dtype_exclude=np.number)),
            ]
        )
        # Median, skala, dan kategori dipelajari sekali dari baris training.
        self.encoder_.fit(self.feature_table(X))
        self.price_tables_ = learn_price_tables(players)
        self.premium_scaler_ = StandardScaler().fit(self.price_context(players))
        return self

    def price_ratio(self, players):
        return price_groups(players).map(self.ratio_).fillna(self.global_ratio_)

    def price_context(self, X):
        reference = expected_log_price(self.price_tables_, X)
        premium = market_premium(X, reference)
        # Jika harga pasar kosong, klausul memberi perkiraan dengan ketidakpastian berbeda.
        clause_value = X.klausul_pelepasan / self.price_ratio(X)
        active = ~X.nilai_pasar.gt(0) & clause_value.gt(0)
        delta = (np.log(clause_value.where(active)) - reference).clip(-3, 3).fillna(0)
        premium["premi_klausul"] = delta
        premium["jenuh_klausul"] = np.tanh(delta / 0.3)
        return premium.fillna(0)

    def feature_table(self, raw):
        X = prepare_player(raw)
        base = X.drop(columns=["nilai_pasar", "klausul_pelepasan", "gaji"])
        # Untuk fitur harga, hanya sumber positif yang bisa dipakai di dalam logaritma.
        market = X.nilai_pasar.gt(0)
        clause = X.klausul_pelepasan.gt(0)
        money = X.assign(klausul_pelepasan=X.klausul_pelepasan.where(clause))
        ratio = self.price_ratio(X)
        extra = financial_features(money, ratio, self.knots_)
        extra.update(evidence_features(money, ratio))
        scores = skill_profiles(X)
        # Posisi di luar keluarga training memakai profil soft seperti posisi kosong.
        roles = X.posisi_utama.where(position_family(X).isin(self.centers_.index))
        skill_input = X.assign(posisi_utama=roles)
        extra.update(detailed_skills(skill_input, scores, self.centers_, self.metric_))
        extra["tahun"] = X.usia.clip(18, 36).astype(str)
        use_clause = ~market & clause
        extra.update(availability_features(money, scores, clause_is_source=use_clause))
        return pd.concat([base, pd.DataFrame(extra, index=X.index)], axis=1)

    def transform(self, X):
        X = fill_from_proxies(X, self.proxies_)
        base_features = self.encoder_.transform(self.feature_table(X))
        prices = self.premium_scaler_.transform(self.price_context(clean_bola(X)))
        return np.column_stack([base_features, prices])

    def get_feature_names_out(self):
        names = self.encoder_.get_feature_names_out()
        return np.r_[names, self.premium_scaler_.get_feature_names_out()]
