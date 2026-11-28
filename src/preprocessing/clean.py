import numpy as np


def clean_phishing(df, fix_nan=True):
    # So far baru nemu ini, nanti kalau perlu cleaning lagi tinggal tambahin di function ini
    cleaned = df.copy()

    if fix_nan:
        for col in ["usia_domain", "durasi_registrasi_domain"]:
            if col in cleaned.columns:
                cleaned[col] = cleaned[col].replace(-1, np.nan)

    return cleaned


def clean_bola(df):
    # Same as above
    cleaned = df.copy()

    for col in ["posisi_utama", "kaki_dominan", "tipe_badan"]:
        if col in cleaned.columns:
            not_null = cleaned[col].notnull()
            cleaned.loc[not_null, col] = cleaned.loc[not_null, col].astype(str).str.strip()

    return cleaned
