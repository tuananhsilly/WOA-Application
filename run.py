import numpy as np
import matplotlib.pyplot as plt

# 1. Định nghĩa bài toán cần tối ưu (Hàm Sphere)
# Hàm mục tiêu: f(x) = x1^2 + x2^2 + ... + xn^2
# Mục tiêu: Tìm bộ x để f(x) tiến về 0
def objective_function(x):
    return np.sum(x**2)

class WhaleOptimizationAlgorithm:
    def __init__(self, obj_func, dim, pop_size, max_iter, lb, ub):
        self.obj_func = obj_func  # Hàm mục tiêu
        self.dim = dim            # Số chiều (số biến)
        self.pop_size = pop_size  # Số lượng cá voi
        self.max_iter = max_iter  # Số vòng lặp tối đa
        self.lb = lb              # Giới hạn dưới (Lower bound)
        self.ub = ub              # Giới hạn trên (Upper bound)
        
        # Khởi tạo vị trí ngẫu nhiên cho đàn cá voi
        self.positions = np.random.uniform(lb, ub, (pop_size, dim))
        self.fitness = np.zeros(pop_size)
        self.best_score = float("inf") # Giá trị tốt nhất (ban đầu là vô cùng lớn)
        self.best_pos = np.zeros(dim)  # Vị trí tốt nhất
        self.convergence_curve = []    # Lưu lịch sử để vẽ biểu đồ

    def optimize(self):
        # Tính toán fitness ban đầu
        for i in range(self.pop_size):
            self.fitness[i] = self.obj_func(self.positions[i])
            if self.fitness[i] < self.best_score:
                self.best_score = self.fitness[i]
                self.best_pos = self.positions[i].copy()

        # Bắt đầu vòng lặp chính (Time t)
        for t in range(self.max_iter):
            # a giảm tuyến tính từ 2 xuống 0
            a = 2 - t * (2 / self.max_iter) 

            for i in range(self.pop_size):
                # Các tham số ngẫu nhiên
                r = np.random.rand()
                A = 2 * a * r - a  # Vector A
                C = 2 * np.random.rand() # Vector C
                p = np.random.rand() # Xác suất chọn hành vi
                l = np.random.uniform(-1, 1) # Tham số cho xoắn ốc
                b = 1 # Hằng số hình dạng xoắn ốc

                # Giai đoạn 1: Săn mồi (Exploitation)
                if p < 0.5:
                    if abs(A) < 1:
                        # 1.1 Bao vây con mồi (Encircling Prey)
                        # D = |C * X_best - X_current|
                        D = abs(C * self.best_pos - self.positions[i])
                        # X_new = X_best - A * D
                        self.positions[i] = self.best_pos - A * D
                    
                    # Giai đoạn 2: Tìm kiếm (Exploration)
                    else: # abs(A) >= 1
                        # 1.2 Tìm kiếm con mồi ngẫu nhiên (Search for Prey)
                        # Chọn một cá voi ngẫu nhiên trong đàn
                        rand_idx = np.random.randint(0, self.pop_size)
                        X_rand = self.positions[rand_idx]
                        
                        D = abs(C * X_rand - self.positions[i])
                        self.positions[i] = X_rand - A * D
                
                # Giai đoạn 3: Tấn công bong bóng (Bubble-net Attacking) ---
                else: # p >= 0.5
                    # 2. Di chuyển xoắn ốc (Spiral Update)
                    # D' = |X_best - X_current|
                    D_prime = abs(self.best_pos - self.positions[i])
                    # X_new = D' * e^(bl) * cos(2pi*l) + X_best
                    self.positions[i] = D_prime * np.exp(b * l) * np.cos(2 * np.pi * l) + self.best_pos

            self.positions = np.clip(self.positions, self.lb, self.ub)

            for i in range(self.pop_size):
                fitness = self.obj_func(self.positions[i])
                if fitness < self.best_score:
                    self.best_score = fitness
                    self.best_pos = self.positions[i].copy()
            
            self.convergence_curve.append(self.best_score)
            
            if t % 10 == 0:
                print(f"Iteration {t}: Best Cost = {self.best_score:.6f}")

        return self.best_pos, self.best_score, self.convergence_curve


if __name__ == "__main__":
    # Tham số 
    dimension = 30       # Bài toán 30 biến số
    population = 50      # 50 cá voi
    iterations = 100     # Chạy 100 lần lặp
    lower_bound = -100   # Giới hạn tìm kiếm [-100, 100]
    upper_bound = 100

    woa = WhaleOptimizationAlgorithm(objective_function, dimension, population, iterations, lower_bound, upper_bound)
    best_pos, best_score, curve = woa.optimize()

    print("\n--- KẾT QUẢ ---")
    print(f"Giá trị tối ưu tìm được: {best_score}")
    print(f"Vị trí tối ưu (xấp xỉ [0,0...]): {best_pos[:5]} ...")

    # Vẽ biểu đồ hội tụ
    plt.figure(figsize=(10, 5))
    plt.plot(curve, color='blue', linewidth=2)
    plt.title('Đường cong hội tụ của WOA (Hàm Sphere)')
    plt.xlabel('Vòng lặp (Iteration)')
    plt.ylabel('Giá trị hàm mục tiêu (Fitness)')
    plt.grid(True)
    plt.show()