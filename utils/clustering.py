import numpy as np
from sklearn.cluster import KMeans

class ClientClusterer:
    """客户端聚类器"""
    def __init__(self, num_experts=3):
        self.num_experts = num_experts
        self.kmeans = KMeans(n_clusters=num_experts, random_state=42)
        self.cluster_centers = None
        self.prev_assignments = None
    
    def fit(self, phi_vectors):
        """
        Args:
            phi_vectors: [num_clients, phi_dim]
        Returns:
            assignments: [num_clients]，每个客户端的簇标签
        """
        assignments = self.kmeans.fit_predict(phi_vectors)
        self.cluster_centers = self.kmeans.cluster_centers_
        
        # 计算迁移率
        migration_rate = 0.0
        if self.prev_assignments is not None:
            changed = (assignments != self.prev_assignments).sum()
            migration_rate = changed / len(assignments)
        
        self.prev_assignments = assignments.copy()
        return assignments, migration_rate
    
    def predict(self, phi):
        """为新客户端分配簇"""
        return self.kmeans.predict(phi.reshape(1, -1))[0]