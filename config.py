import argparse

def get_args():
    parser = argparse.ArgumentParser()
    
    # 基础设置
    parser.add_argument('--dataset', type=str, default='cifar10')
    parser.add_argument('--num_clients', type=int, default=10)
    parser.add_argument('--num_classes', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--local_epochs', type=int, default=5)
    
    # 训练设置
    parser.add_argument('--rounds', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--device', type=str, default='cuda')
    
    # Non-IID 设置
    parser.add_argument('--noniid_type', type=str, default='extreme', 
                        choices=['extreme', 'dirichlet'])
    parser.add_argument('--alpha', type=float, default=0.5, 
                        help='Dirichlet alpha for non-IID')
    
    # 方法选择
    parser.add_argument('--method', type=str, default='shift_aware',
                        choices=['fedavg', 'fedprox', 'shift_aware'])
    
    # Shift-Aware 专属参数
    parser.add_argument('--num_experts', type=int, default=3)
    parser.add_argument('--phi_dim', type=int, default=128, 
                        help='Dimension of shift vector φ')
    parser.add_argument('--cluster_freq', type=int, default=5, 
                        help='Re-cluster every N rounds')
    parser.add_argument('--migration_threshold', type=float, default=0.1,
                        help='Freeze clustering when migration < 10%')
    parser.add_argument('--alpha_t', type=float, default=1.0,
                        help='Weight for task loss')
    parser.add_argument('--beta_t_initial', type=float, default=1.0,
                        help='Initial weight for shift loss')
    parser.add_argument('--beta_decay_rounds', type=int, default=30,
                        help='Rounds to decay beta to 0.1')
    
    # FedProx 专属
    parser.add_argument('--mu', type=float, default=0.01,
                        help='FedProx proximal term')
    
    # 日志
    parser.add_argument('--log_dir', type=str, default='logs/')
    parser.add_argument('--save_dir', type=str, default='checkpoints/')
    
    return parser.parse_args()