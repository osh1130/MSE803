# 🏡 回归建模流程总结（适用于房价/保险等数值预测）

---

## 1. 数据准备阶段

### 🔹 数据加载与初步理解
- 读取数据集（如 CSV）
- 使用 `.info()`、`.describe()` 查看字段信息、数据类型、缺失值等
- 明确目标变量（如 `price`, `charges`）

### 🔹 缺失值处理
- 检查是否存在缺失 (`isnull().sum()`)
- 决定填充（均值/中位数/众数）或删除记录/特征

---

## 2. 数据探索（EDA）

### 🔹 单变量分析（Univariate）
- 连续变量：直方图（`histplot`）、箱线图（`boxplot`）查看分布和异常值
- 类别变量：`countplot` 查看每类数量

### 🔹 双变量分析（Bivariate）
- 连续 vs 连续：散点图（`scatterplot`）查看相关性
- 类别 vs 连续：`boxplot` 查看不同类别下目标值分布

### 🔹 多变量分析
- `pairplot` 探查多个变量之间关系
- `heatmap` 查看相关性矩阵（`df.corr()`）

---

## 3. 数据预处理

### 🔹 类别变量编码
- 使用 `get_dummies()`（哑变量）将非数值列转换为数值
- 可选：使用 `LabelEncoder` 对有序类别编码

### 🔹 特征缩放（如有必要）
- 使用 `StandardScaler` / `MinMaxScaler` 统一变量尺度（特别适用于线性回归、KNN）

### 🔹 异常值处理
- 利用箱线图判断异常值
- 使用 IQR 方法过滤离群值（Q1 - 1.5 * IQR ~ Q3 + 1.5 * IQR）

---

## 4. 特征选择

### 🔹 方法 1：相关性分析
- 丢掉与目标变量无关或与其他特征高度相关的变量

### 🔹 方法 2：统计分析
- 使用 `statsmodels.OLS` 检查变量的 p 值（<0.05 为显著）

### 🔹 方法 3：基于模型的选择
- 使用 RFE、LassoCV、随机森林等模型挑选重要特征

---

## 5. 训练集/测试集划分

- 使用 `train_test_split` 按比例划分训练集与测试集（例如 70/30）

---

## 6. 模型训练

### 🔹 模型选择
- 基础：`LinearRegression`
- 正则化：`Lasso`, `Ridge`
- 非线性：`RandomForest`, `XGBoost`, `SVR`
- 拓展：`PolynomialFeatures`（多项式回归）

### 🔹 模型训练
- `.fit(X_train, y_train)`

---

## 7. 模型评估

### 🔹 回归评估指标
- `R²`：解释方差比例，越接近 1 越好
- `MAE`：平均绝对误差
- `MSE`, `RMSE`：平均/平方误差

### 🔹 误差可视化
- 残差图（预测值 - 实际值分布）
- `histplot(residuals)` 检查误差是否正态分布

### 🔹 交叉验证（推荐）
- 使用 `cross_val_score` 检查模型稳定性

---

## 8. 模型解释

### 🔹 线性模型
- 系数（coef_）和截距（intercept_）
- 使用 `statsmodels` 看 p 值和置信区间

### 🔹 Tree 模型
- 查看 `feature_importances_`

### 🔹 可解释性工具
- 使用 `SHAP`, `LIME` 等可解释模型贡献

---

## 9. 模型优化（可选）

- 使用 `GridSearchCV` / `RandomizedSearchCV` 进行参数调优
- 添加多项式特征、交互项、删减特征做实验

---

## 10. 最终输出

- 生成预测值，输出 CSV 报告
- 使用 `joblib` / `pickle` 保存训练好的模型
