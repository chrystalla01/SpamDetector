"""data_split_database_connection.py

Creates five persistent, stratified data splits from the master email_embeddings
table and stores them as lightweight foreign-key tables in the same SQLite DB:

* outlier_set          – 1 % most distant points via K-means
* global_test_set      – 18 % final test set
* meta_classifier_set  – 15 % validation for a meta-model
* classifier_pool_set  – 50 % base-classifier pool
* dsel_set             – 15 % DSEL (dynamic-selection) set

Public getters mirror all three retrieval helpers of
EmbeddingsDatabaseConnection (SBERT vectors, sparse count-vectors, raw text).
"""

from __future__ import annotations

# ─────────────────────────── Environment guard ──────────────────────────────
import os, warnings, math, json, sqlite3
from typing import Any, Dict, List, Tuple

# keep BLAS to one thread on Windows to avoid 0xC0000005 crashes
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

warnings.filterwarnings(
    "ignore",
    message="Could not find the number of physical cores",
    module=r"joblib\.externals\.loky\.backend\.context",
)

# ───────────────────────────── 3rd-party imports ────────────────────────────
from threadpoolctl import threadpool_limits
import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, vstack
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans as SKKMeans


# ─────────────────────────── internal imports ───────────────────────────────
from spam_detector.vectorizers.vectorizers import CountVectorizer
from spam_detector.common.abstract_singleton import AbstractSingleton
from spam_detector.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from spam_detector.util.debug import Log

# ───────────────────────────── Split ratios ─────────────────────────────────
SPLIT_RATIOS: Dict[str, float] = {
    "outlier": 0.01,
    "global_test": 0.18,
    "meta_classifier": 0.15,
    "classifier_pool": 0.50,
    "dsel": 0.15,
}
assert abs(sum(SPLIT_RATIOS.values()) - 0.99) < 1e-6
_RANDOM_STATE = 42

# ════════════════════  Main singleton  ══════════════════════════════════════
class DataSplitDatabaseConnection(AbstractSingleton["DataSplitDatabaseConnection"]):
    """Provides split-aware getters compatible with EmbeddingsDatabaseConnection."""

    # ───────────────────────── life-cycle hooks ────────────────────────────
    def _init_hook(self) -> None:
        base_db = EmbeddingsDatabaseConnection.get_instance()
        db_path = base_db.connection.execute("PRAGMA database_list").fetchone()[2]

        self.connection = sqlite3.connect(db_path)
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.cursor = self.connection.cursor()

        self._ensure_tables_exist()
        self._populate_tables_if_empty()

        self._feature_count = CountVectorizer().get_feature_count()

    # ─────────────────────── public getters (SBERT) ────────────────────────
    def get_global_test_vectors_labels(self):
        return self._get_vectors_labels_from_table("global_test_set")

    def get_meta_classifier_vectors_labels(self):
        return self._get_vectors_labels_from_table("meta_classifier_set")

    def get_classifier_pool_vectors_labels(self):
        return self._get_vectors_labels_from_table("classifier_pool_set")

    def get_dsel_vectors_labels(self):
        return self._get_vectors_labels_from_table("dsel_set")

    def get_outlier_vectors_labels(self):
        return self._get_vectors_labels_from_table("outlier_set")
    
    def _get_oneclass_vectors_labels_from_table(self) -> Tuple[NDArray[np.float32], NDArray[np.int32]]:
        rows = self.cursor.execute(
            f"""
            SELECT e.embedding, e.label
            FROM email_embeddings e
            JOIN classifier_pool_set s ON e.id = s.embedding_id
            WHERE e.label=0
            ORDER BY e.id
            """
        ).fetchall()
        vectors = np.asarray([json.loads(r[0]) for r in rows], dtype=np.float32)
        labels = np.asarray([r[1] for r in rows], dtype=np.int32)
        return vectors, labels

    # ────────────── public getters (sparse count vectors) ──────────────────
    def get_global_test_count_vectors_labels(self):
        return self._get_count_vectors_labels_from_table("global_test_set")

    def get_meta_classifier_count_vectors_labels(self):
        return self._get_count_vectors_labels_from_table("meta_classifier_set")

    def get_classifier_pool_count_vectors_labels(self):
        return self._get_count_vectors_labels_from_table("classifier_pool_set")

    def get_dsel_count_vectors_labels(self):
        return self._get_count_vectors_labels_from_table("dsel_set")

    def get_outlier_count_vectors_labels(self):
        return self._get_count_vectors_labels_from_table("outlier_set")

    # ────────────── public getters (raw strings) ───────────────────────────
    def get_global_test_strings_labels(self):
        return self._get_strings_labels_from_table("global_test_set")

    def get_meta_classifier_strings_labels(self):
        return self._get_strings_labels_from_table("meta_classifier_set")

    def get_classifier_pool_strings_labels(self):
        return self._get_strings_labels_from_table("classifier_pool_set")

    def get_dsel_strings_labels(self):
        return self._get_strings_labels_from_table("dsel_set")

    def get_outlier_strings_labels(self):
        return self._get_strings_labels_from_table("outlier_set")

    # ───────────────────────── table management ────────────────────────────
    def _ensure_tables_exist(self) -> None:
        for name in (
                "global_test_set",
                "meta_classifier_set",
                "classifier_pool_set",
                "dsel_set",
                "outlier_set",
        ):
            self.cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {name} (
                    embedding_id INTEGER PRIMARY KEY,
                    distance REAL DEFAULT NULL,
                    FOREIGN KEY (embedding_id) REFERENCES email_embeddings(id)
                )
                """
            )
        self.connection.commit()

    def _populate_tables_if_empty(self) -> None:
        already = all(
            self.cursor.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0] > 0
            for tbl in (
                "outlier_set",
                "global_test_set",
                "meta_classifier_set",
                "classifier_pool_set",
                "dsel_set",
            )
        )
        if already:
            return

        Log().info("Generating data-split tables …", self)
        with threadpool_limits(1, "blas"):          # keep BLAS single-threaded
            self._populate_tables()
        Log().info("Data-split tables populated.", self)

    # ────────────────────────── splitting logic ────────────────────────────
    def _populate_tables(self) -> None:
        rows = self.cursor.execute(
            """
            SELECT e.id, e.embedding, e.label, v.vector
            FROM email_embeddings e
            LEFT JOIN count_email_vectors v ON v.id = e.id
            ORDER BY e.id
            """
        ).fetchall()

        ids: NDArray[np.int32] = np.asarray([r[0] for r in rows], dtype=np.int32)
        embeddings: NDArray[np.float32] = np.asarray([json.loads(r[1]) for r in rows], dtype=np.float32)
        labels: NDArray[np.int32] = np.asarray([r[2] for r in rows], dtype=np.int32)

        total_n = len(labels)
        Log().debug(f"Total datapoints: {total_n}", self)

        # 1) K-means outliers ------------------------------------------------
        n_outliers = max(1, math.floor(total_n * SPLIT_RATIOS["outlier"]))
        n_clusters = max(2, int(math.sqrt(total_n / 2)))
        Log().debug(f"K-means with k={n_clusters}", self)



        Log().debug("Using scikit-learn KMeans (CPU)", self)
        with threadpool_limits(1, "blas"):
            km = SKKMeans(
                n_clusters=n_clusters,
                random_state=_RANDOM_STATE,
                n_init="auto",
                algorithm="elkan",
            )
            dists = km.fit_transform(embeddings).min(axis=1)

        out_idx = np.argsort(dists)[-n_outliers:]
        self.cursor.executemany(
            "INSERT INTO outlier_set (embedding_id, distance) VALUES (?, ?)",
            [(int(ids[i]), float(dists[i])) for i in out_idx],
        )
        self.connection.commit()

        keep_mask = np.ones(total_n, bool)
        keep_mask[out_idx] = False
        ids_ok = ids[keep_mask]
        y_ok = labels[keep_mask]

        # 2) Global test split ----------------------------------------------
        ids_rest, ids_test, y_rest, y_test = train_test_split(
            ids_ok,
            y_ok,
            test_size=SPLIT_RATIOS["global_test"],
            stratify=y_ok,
            random_state=_RANDOM_STATE,
        )
        self.cursor.executemany(
            "INSERT INTO global_test_set (embedding_id) VALUES (?)",
            [(int(i),) for i in ids_test],
        )

        # 3) meta / pool / dsel ---------------------------------------------
        rem_ratio = 1.0 - SPLIT_RATIOS["global_test"]
        meta_ratio = SPLIT_RATIOS["meta_classifier"] / rem_ratio
        pool_ratio = SPLIT_RATIOS["classifier_pool"] / rem_ratio

        ids_tmp, ids_meta, y_tmp, y_meta = train_test_split(
            ids_rest,
            y_rest,
            test_size=meta_ratio,
            stratify=y_rest,
            random_state=_RANDOM_STATE,
        )
        self.cursor.executemany(
            "INSERT INTO meta_classifier_set (embedding_id) VALUES (?)",
            [(int(i),) for i in ids_meta],
        )

        ids_dsel, ids_pool, _, _ = train_test_split(
            ids_tmp,
            y_tmp,
            test_size=pool_ratio,
            stratify=y_tmp,
            random_state=_RANDOM_STATE,
        )
        self.cursor.executemany(
            "INSERT INTO classifier_pool_set (embedding_id) VALUES (?)",
            [(int(i),) for i in ids_pool],
        )
        self.cursor.executemany(
            "INSERT INTO dsel_set (embedding_id) VALUES (?)",
            [(int(i),) for i in ids_dsel],
        )
        self.connection.commit()

        Log().debug(
            f"Split counts → outliers={n_outliers}, "
            f"test={len(ids_test)}, meta={len(ids_meta)}, "
            f"pool={len(ids_pool)}, dsel={len(ids_dsel)}",
            self,
        )

    # ───────────────────────── helper: deserialize ─────────────────────────
    def _deserialize_sparse_row(self, json_str: str) -> csr_matrix:
        d = json.loads(json_str)
        indices = list(map(int, d.keys()))
        data = list(map(float, d.values()))
        return csr_matrix(
            (data, ([0] * len(indices), indices)),
            shape=(1, self._feature_count),
        )

    # ─────────── helpers: retrieval from a split table ─────────────────────
    def _get_vectors_labels_from_table(
            self, table: str
    ) -> Tuple[NDArray[np.float32], NDArray[np.int32]]:
        rows = self.cursor.execute(
            f"""
            SELECT e.embedding, e.label
            FROM email_embeddings e
            JOIN {table} s ON e.id = s.embedding_id
            ORDER BY e.id
            """
        ).fetchall()
        vectors = np.asarray([json.loads(r[0]) for r in rows], dtype=np.float32)
        labels = np.asarray([r[1] for r in rows], dtype=np.int32)
        return vectors, labels

    def _get_count_vectors_labels_from_table(
            self, table: str
    ) -> Tuple[csr_matrix, List[int]]:
        rows = self.cursor.execute(
            f"""
            SELECT v.vector, e.label
            FROM count_email_vectors v
            JOIN {table} s ON v.id = s.embedding_id
            JOIN email_embeddings e ON e.id = s.embedding_id
            ORDER BY v.id
            """
        ).fetchall()
        csr_rows = [self._deserialize_sparse_row(r[0]) for r in rows]
        X = vstack(csr_rows).astype(np.int32)
        y = [int(r[1]) for r in rows]
        return X, y

    def _get_strings_labels_from_table(
            self, table: str
    ) -> Tuple[List[str], List[int]]:
        rows = self.cursor.execute(
            f"""
            SELECT e.sentence, e.label
            FROM email_embeddings e
            JOIN {table} s ON e.id = s.embedding_id
            ORDER BY e.id
            """
        ).fetchall()
        return [r[0] for r in rows], [int(r[1]) for r in rows]

if __name__ == "__main__":
    db = DataSplitDatabaseConnection.get_instance()

    for name, getter in [
        ("global_test", db.get_global_test_strings_labels),
        ("meta_classifier", db.get_meta_classifier_strings_labels),
        ("classifier_pool", db.get_classifier_pool_strings_labels),
        ("dsel", db.get_dsel_strings_labels),
        ("outlier", db.get_outlier_strings_labels),
    ]:
        strings, labels = getter()
        print(f"{name:16} → {len(labels):6} samples | example: {strings[0][:60]!r}  label={labels[0]}")
