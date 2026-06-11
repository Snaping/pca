import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest


FEATURE_COLUMNS = ["AnnualSpending", "Frequency", "Recency"]

CLUSTER_LABELS = {
    0: "高价值活跃客户",
    1: "中等价值常规客户",
    2: "低价值低频客户",
    3: "沉睡流失客户",
}


def determine_optimal_k(X, max_k=10):
    inertias = []
    K_range = range(1, max_k + 1)
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)

    deltas = np.diff(inertias)
    delta_deltas = np.diff(deltas)
    optimal_k = np.argmin(delta_deltas) + 2
    return optimal_k, inertias


class CustomerClusterEngine:
    def __init__(self, n_clusters=None):
        self.n_clusters = n_clusters
        self.scaler = StandardScaler()
        self.kmeans = None
        self.pca = PCA(n_components=2, random_state=42)
        self.isolation_forest = IsolationForest(
            contamination=0.05, random_state=42, n_estimators=100
        )
        self.feature_means_ = None
        self.feature_stds_ = None

    def fit(self, df):
        X = df[FEATURE_COLUMNS].values
        X_scaled = self.scaler.fit_transform(X)

        if self.n_clusters is None:
            self.n_clusters, _ = determine_optimal_k(X_scaled)

        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        cluster_labels = self.kmeans.fit_predict(X_scaled)

        X_pca = self.pca.fit_transform(X_scaled)

        anomalies = self.isolation_forest.fit_predict(X_scaled)
        anomaly_flags = anomalies == -1

        self.feature_means_ = self.scaler.mean_
        self.feature_stds_ = self.scaler.scale_

        results = df.copy()
        results["Cluster"] = cluster_labels
        results["PC1"] = X_pca[:, 0]
        results["PC2"] = X_pca[:, 1]
        results["IsAnomaly"] = anomaly_flags
        return results

    def predict(self, customer_data):
        if self.kmeans is None:
            raise RuntimeError("Model not fitted yet. Call fit() first.")
        data_array = np.array([[customer_data["AnnualSpending"],
                                customer_data["Frequency"],
                                customer_data["Recency"]]])
        X_scaled = self.scaler.transform(data_array)
        cluster = int(self.kmeans.predict(X_scaled)[0])
        distances = self.kmeans.transform(X_scaled)[0]
        nearest_center_idx = int(np.argmin(distances))
        nearest_center = self.kmeans.cluster_centers_[nearest_center_idx].tolist()
        nearest_center_original = [
            round(v * std + mean, 2)
            for v, mean, std in zip(
                nearest_center, self.feature_means_, self.feature_stds_
            )
        ]
        return {
            "cluster": cluster,
            "cluster_label": CLUSTER_LABELS.get(cluster, f"Cluster {cluster}"),
            "distance_to_center": float(np.min(distances)),
            "nearest_center_original_scale": {
                "AnnualSpending": nearest_center_original[0],
                "Frequency": nearest_center_original[1],
                "Recency": nearest_center_original[2],
            },
        }

    def get_cluster_centers(self, original_scale=True):
        if self.kmeans is None:
            return []
        centers = self.kmeans.cluster_centers_

        center_data = []
        for i, center in enumerate(centers):
            if original_scale and self.feature_means_ is not None:
                center_original = [
                    round(v * std + mean, 2)
                    for v, mean, std in zip(
                        center, self.feature_means_, self.feature_stds_
                    )
                ]
            else:
                center_original = [round(v, 2) for v in center]

            center_data.append({
                "cluster": i,
                "AnnualSpending": center_original[0],
                "Frequency": center_original[1],
                "Recency": center_original[2],
            })

        spending_values = [c["AnnualSpending"] for c in center_data]
        freq_values = [c["Frequency"] for c in center_data]
        recency_values = [c["Recency"] for c in center_data]

        import statistics
        spending_med = statistics.median(spending_values)
        freq_med = statistics.median(freq_values)
        recency_med = statistics.median(recency_values)

        def score_cluster(c):
            s = 0
            if c["AnnualSpending"] > spending_med:
                s += 1
            if c["Frequency"] > freq_med:
                s += 1
            if c["Recency"] < recency_med:
                s += 1
            return s

        for c in center_data:
            c["score"] = score_cluster(c)

        center_data.sort(key=lambda c: (c["score"], c["AnnualSpending"]), reverse=True)

        n = len(center_data)
        for rank, c in enumerate(center_data):
            if rank < max(1, n // 4):
                c["label"] = "高价值活跃客户"
                c["description"] = "年消费高、购买频繁、近期有购买"
            elif rank < max(2, n // 2):
                c["label"] = "中等价值常规客户"
                c["description"] = "消费和频次中等，最近有互动"
            elif c["AnnualSpending"] < spending_med * 0.3 and c["Recency"] > recency_med * 1.5:
                c["label"] = "沉睡流失客户"
                c["description"] = "消费极低或长时间未购买"
            else:
                c["label"] = "低价值低频客户"
                c["description"] = "消费较低，购买频率不高"

        center_data.sort(key=lambda x: x["cluster"])

        return [{
            "cluster": c["cluster"],
            "label": c["label"],
            "description": c["description"],
            "AnnualSpending": c["AnnualSpending"],
            "Frequency": c["Frequency"],
            "Recency": c["Recency"],
        } for c in center_data]

    def get_elbow_data(self, df):
        X = self.scaler.fit_transform(df[FEATURE_COLUMNS].values)
        optimal_k, inertias = determine_optimal_k(X)
        return optimal_k, list(enumerate(inertias, start=1))


def compute_sankey_data(df, feature_cols=FEATURE_COLUMNS, n_clusters=4):
    months = sorted(df["Month"].unique())
    scaler = StandardScaler()
    monthly_clusters = {}

    for month in months:
        month_df = df[df["Month"] == month]
        X = scaler.fit_transform(month_df[feature_cols].values)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        monthly_clusters[month] = dict(zip(month_df["CustomerID"], labels))

    sankey_links = []
    for i in range(len(months) - 1):
        src_month = months[i]
        dst_month = months[i + 1]
        src_clusters = monthly_clusters[src_month]
        dst_clusters = monthly_clusters[dst_month]

        common_ids = set(src_clusters.keys()) & set(dst_clusters.keys())
        transition_matrix = {}
        for cid in common_ids:
            src_c = src_clusters[cid]
            dst_c = dst_clusters[cid]
            key = (src_c, dst_c)
            transition_matrix[key] = transition_matrix.get(key, 0) + 1

        for (src_c, dst_c), count in transition_matrix.items():
            sankey_links.append({
                "source": f"第{src_month}月_簇{src_c}",
                "target": f"第{dst_month}月_簇{dst_c}",
                "value": count,
            })

    all_nodes = []
    node_map = {}
    for link in sankey_links:
        for key in ["source", "target"]:
            if link[key] not in node_map:
                node_map[link[key]] = len(all_nodes)
                all_nodes.append(link[key])

    node_indices = []
    for link in sankey_links:
        node_indices.append({
            "source_idx": node_map[link["source"]],
            "target_idx": node_map[link["target"]],
            "value": link["value"],
            "source_label": link["source"],
            "target_label": link["target"],
        })

    colors = ["#636efa", "#ef553b", "#00cc96", "#ab63fa", "#ffa15a", "#19d3f3"]
    node_colors = []
    for node in all_nodes:
        if "簇0" in node:
            node_colors.append(colors[0])
        elif "簇1" in node:
            node_colors.append(colors[1])
        elif "簇2" in node:
            node_colors.append(colors[2])
        elif "簇3" in node:
            node_colors.append(colors[3])
        else:
            node_colors.append(colors[4])

    return {
        "nodes": all_nodes,
        "node_colors": node_colors,
        "links": node_indices,
    }