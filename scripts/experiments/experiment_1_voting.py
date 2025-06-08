
import gc
from spam_detector.database import DataSplitDatabaseConnection
from spam_detector.des import DESFactory
from spam_detector.util import Log
from sklearn.metrics import accuracy_score

X_test_str, placeholder = DataSplitDatabaseConnection().get_global_test_strings_labels()
X_test_sbert, y_test = DataSplitDatabaseConnection().get_global_test_vectors_labels()
del placeholder
gc.collect()

Log().info("Setting up KNORA-BI ensembles with 3 voting systems...")

des1 = DESFactory().KNORA_BI(k=3, voting='majority')
des2 = DESFactory().KNORA_BI(k=3, voting='weighted')
des3 = DESFactory().KNORA_BI(k=3, voting='meta')

Log().info("Predicting on ensembles...")

y_pred1 = des1.predict(X=X_test_str, X_sbert=X_test_sbert)
y_pred2 = des2.predict(X=X_test_str, X_sbert=X_test_sbert)
y_pred3 = des3.predict(X=X_test_str, X_sbert=X_test_sbert)

acc_knorabi_majority= accuracy_score(y_pred=y_pred1, y_true=y_test)
acc_knorabi_weighted=accuracy_score(y_pred=y_pred2, y_true=y_test)
acc_knorabi_meta=accuracy_score(y_pred=y_pred3, y_true=y_test)

del des1
del des2
del des3
del y_pred1
del y_pred2
del y_pred3
gc.collect()

Log().info("Setting up KNORA-U ensembles with 3 voting systems...")

des1 = DESFactory().KNORA_U(k=3, voting='majority')
des2 = DESFactory().KNORA_U(k=3, voting='weighted')
des3 = DESFactory().KNORA_U(k=3, voting='meta')

Log().info("Predicting on ensembles...")

y_pred1 = des1.predict(X=X_test_str, X_sbert=X_test_sbert)
y_pred2 = des2.predict(X=X_test_str, X_sbert=X_test_sbert)
y_pred3 = des3.predict(X=X_test_str, X_sbert=X_test_sbert)

acc_knorau_majority= accuracy_score(y_pred=y_pred1, y_true=y_test)
acc_knorau_weighted=accuracy_score(y_pred=y_pred2, y_true=y_test)
acc_knorau_meta=accuracy_score(y_pred=y_pred3, y_true=y_test)

del des1
del des2
del des3
del y_pred1
del y_pred2
del y_pred3
gc.collect()


Log().info("Setting up KNORA-E ensembles with 3 voting systems...")

des1 = DESFactory().KNORA_E(k=3, voting='majority')
des2 = DESFactory().KNORA_E(k=3, voting='weighted')
des3 = DESFactory().KNORA_E(k=3, voting='meta')

Log().info("Predicting on ensembles...")

y_pred1 = des1.predict(X=X_test_str, X_sbert=X_test_sbert)
y_pred2 = des2.predict(X=X_test_str, X_sbert=X_test_sbert)
y_pred3 = des3.predict(X=X_test_str, X_sbert=X_test_sbert)

acc_knorae_majority= accuracy_score(y_pred=y_pred1, y_true=y_test)
acc_knorae_weighted=accuracy_score(y_pred=y_pred2, y_true=y_test)
acc_knorae_meta=accuracy_score(y_pred=y_pred3, y_true=y_test)

del des1
del des2
del des3
del y_pred1
del y_pred2
del y_pred3
gc.collect()


Log().info("Setting up META-DES ensembles with 3 voting systems...")

des1 = DESFactory().META_DES(k=3, voting='majority')
des2 = DESFactory().META_DES(k=3, voting='weighted')
des3 = DESFactory().META_DES(k=3, voting='meta')

Log().info("Predicting on ensembles...")

y_pred1 = des1.predict(X=X_test_str, X_sbert=X_test_sbert)
y_pred2 = des2.predict(X=X_test_str, X_sbert=X_test_sbert)
y_pred3 = des3.predict(X=X_test_str, X_sbert=X_test_sbert)

acc_metades_majority= accuracy_score(y_pred=y_pred1, y_true=y_test)
acc_metades_weighted=accuracy_score(y_pred=y_pred2, y_true=y_test)
acc_metades_meta=accuracy_score(y_pred=y_pred3, y_true=y_test)

del des1
del des2
del des3
del y_pred1
del y_pred2
del y_pred3
gc.collect()

import matplotlib.pyplot as plt
import numpy as np

voting_systems = ['Majority', 'Weighted', 'Meta']
ensembles = ['KNORA-BI', 'KNORA-E', 'KNORA-U', 'META-DES']

accuracy = [
    [acc_knorabi_majority, acc_knorae_majority, acc_knorau_majority, acc_metades_majority],
    [acc_knorabi_weighted, acc_knorae_weighted, acc_knorau_weighted, acc_metades_weighted],
    [acc_knorabi_meta, acc_knorae_meta, acc_knorau_meta, acc_metades_meta],
]

n_voting = len(voting_systems)
n_ensembles = len(ensembles)

bar_width = 0.2
x = np.arange(n_voting)
fig, ax = plt.subplots(figsize=(10, 6))

colors = ['#6a994e', '#0a9396', '#ee9b00', '#9b2226']

for i in range(n_ensembles):
    bars = ax.bar(x + i * bar_width, 
                  [accuracy[j][i] for j in range(n_voting)], 
                  width=bar_width, 
                  label=ensembles[i], 
                  color=colors[i])

    # Accuracy Labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.001,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10)

ax.set_xlabel('Voting System', fontsize=12)
ax.set_ylabel('Accuracy', fontsize=12)
ax.set_title('Comparison of Voting Systems Across Ensembles', fontsize=14)
ax.set_xticks(x + bar_width * (n_ensembles - 1) / 2)
ax.set_xticklabels(voting_systems)
ax.set_ylim([0.85, 1.0]) 
ax.grid(axis='y', linestyle='--', alpha=0.7)
ax.legend()

plt.tight_layout()
plt.show()
