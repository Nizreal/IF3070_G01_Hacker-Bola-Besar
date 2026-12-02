import sys
sys.path.append("../..")

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing.dataset import SEED, load_phishing, separate_xy, split_data
from src.preprocessing.clean import clean_phishing
from src.models.dtl import DecisionTreeModel
from src.utils.submission import make_submission

train_raw, test_raw = load_phishing("data/phishing")
_, X_all, y_all = separate_xy(train_raw)
test_ids, X_test_raw, _ = separate_xy(test_raw)

X_train, X_val, y_train, y_val = split_data(X_all, y_all, val_ratio=0.2, classify=True, seed=SEED)

X_train_clean = clean_phishing(X_train)
X_val_clean = clean_phishing(X_val)
X_test_clean = clean_phishing(X_test_raw)

corr_matrix = X_train_clean.corr().abs()
cols_to_drop = []
col_names = list(corr_matrix.columns)
for i in range(len(col_names)):
    for j in range(i + 1, len(col_names)):
        if corr_matrix.iloc[i, j] > 0.90 and col_names[j] not in cols_to_drop:
            cols_to_drop.append(col_names[j])

print("dropped:", cols_to_drop)
X_train_sel = X_train_clean.drop(columns=cols_to_drop)
X_val_sel = X_val_clean.drop(columns=cols_to_drop)
X_test_sel = X_test_clean.drop(columns=cols_to_drop)

best_auc = -1.0
best_params = None

for depth in [8, 10]:
    for min_split in [40, 60, 80, 100, 150]:
        candidate_model = DecisionTreeModel(
            max_depth=depth,
            min_samples_split=min_split,
            min_gain=1e-4,
            max_candidates=64,
        )
        candidate_model.fit(X_train_sel, y_train)
        val_probs = candidate_model.predict_proba(X_val_sel)
        auc_score = roc_auc_score(y_val, val_probs)
        print("depth:", depth, "min_split:", min_split, "auc:", round(auc_score, 4))
        if auc_score > best_auc:
            best_auc = auc_score
            best_params = (depth, min_split)

print("best params:", best_params)

best_depth, best_min_split = best_params
dtl = DecisionTreeModel(
    max_depth=best_depth,
    min_samples_split=best_min_split,
    min_gain=1e-4,
    max_candidates=64,
)
dtl.fit(X_train_sel, y_train)
dtl_preds = dtl.predict(X_val_sel)
dtl_probs = dtl.predict_proba(X_val_sel)

print("cart acc:", round(accuracy_score(y_val, dtl_preds), 4))
print("cart f1:", round(f1_score(y_val, dtl_preds), 4))
print("cart auc:", round(roc_auc_score(y_val, dtl_probs), 4))

sk_tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=best_depth,
    min_samples_split=best_min_split,
    random_state=SEED,
)
sk_tree.fit(X_train_sel, y_train)
sk_preds = sk_tree.predict(X_val_sel)
sk_probs = sk_tree.predict_proba(X_val_sel)[:, 1]

print("sklearn acc:", round(accuracy_score(y_val, sk_preds), 4))
print("sklearn f1:", round(f1_score(y_val, sk_preds), 4))
print("sklearn auc:", round(roc_auc_score(y_val, sk_probs), 4))

dtl.save("output/dtl_model.pkl")
reloaded_dtl = DecisionTreeModel.load("output/dtl_model.pkl")
reloaded_probs = reloaded_dtl.predict_proba(X_val_sel)
print("reloaded auc:", round(roc_auc_score(y_val, reloaded_probs), 4))

X_all_clean = clean_phishing(X_all)
X_all_sel = X_all_clean.drop(columns=cols_to_drop)
final_dtl = DecisionTreeModel(
    max_depth=best_depth,
    min_samples_split=best_min_split,
    min_gain=1e-4,
    max_candidates=64,
)
final_dtl.fit(X_all_sel, y_all)
final_dtl.save("output/dtl_model_full.pkl")

test_probs = final_dtl.predict_proba(X_test_sel)
make_submission(test_ids, test_probs, "output/sub_dtl.csv")
