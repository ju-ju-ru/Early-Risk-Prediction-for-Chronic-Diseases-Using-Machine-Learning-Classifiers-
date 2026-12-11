# 基於機器學習之慢性病早期風險預測與評估
**Early Risk Prediction for Chronic Diseases Using Machine Learning Classifiers**

國立屏東科技大學 資訊管理系 115 學年度第 1 學期「人工智慧（Artificial Intelligence）」期末專題

## 📌 專案簡介
本專案運用機器學習演算法針對**「糖尿病（Diabetes）」**與**「心臟病（Heart Disease）」**建構非侵入性早期風險預測模型。透過對超過 25 萬筆美國 CDC BRFSS 2015 健康調查資料進行前處理（BMI 離群值過濾、70/15/15 分層抽樣、防資料洩漏 Z-score 標準化），比較 Logistic Regression、Decision Tree 與 Random Forest 於三組隨機種子（`42, 43, 44`）下的分類表現，並結合代價敏感學習（`class_weight='balanced'`）、驗證集最佳 $F_1$ 閾值調校與 SHAP 特徵歸因分析，最終整合成 **Gradio 互動式網頁風險評估原型系統**。

---

## 🛠️ 執行環境與相依套件
* **執行平台**：Google Colab / Python 3.10.12
* **硬體建議**：CPU 多核心環境（支援 `n_jobs=-1` 平行加速）或 GPU 環境
* **主要套件與版本**：
  * `scikit-learn == 1.4.1`
  * `pandas == 2.2.0`
  * `numpy == 1.26.4`
  * `matplotlib == 3.8.2`
  * `seaborn == 0.13.2`
  * `shap == 0.45.0`
  * `gradio == 4.44.0`
  * `joblib`

### 本地端環境安裝指令
```bash
pip install scikit-learn==1.4.1 pandas==2.2.0 numpy==1.26.4 matplotlib==3.8.2 seaborn==0.13.2 shap==0.45.0 gradio==4.44.0 joblib
```
##📂 資料取得方式本專案使用  
Kaggle 公開去識別化資料集（授權：CC0 Public Domain，源自美國 CDC BRFSS 2015 調查）：糖尿病健康指標資料集（Diabetes Health Indicators Dataset）下載網址：https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset使用檔案：diabetes_012_health_indicators_BRFSS2015.csv（原始 253,680 筆，經 BMI 過濾後保留 253,096 筆）心臟病健康指標資料集（Heart Disease Health Indicators Dataset）下載網址：https://www.kaggle.com/datasets/alexteboul/heart-disease-health-indicators-dataset使用檔案：heart_disease_health_indicators_BRFSS2015.csv（原始 253,680 筆，經 BMI 過濾後保留 253,096 筆）資料放置說明：請將上述兩個 .csv 檔案下載後，放置於專案根目錄（或 Google Colab /content/ 目錄）下即可直接執行程式。🚀 執行步驟方式一：透過 Google Colab 一鍵執行（推薦）開啟本專案之 Colab Notebook：點此開啟 Colab Notebook點選左側工具欄「檔案」圖示，上傳 diabetes_012_health_indicators_BRFSS2015.csv 與 heart_disease_health_indicators_BRFSS2015.csv。點選上方選單「執行階段 (Runtime)」 $\rightarrow$「全部執行 (Run all)」，程式將依序執行：步驟 1：資料載入、BMI 離群值過濾（10–70）、70/15/15 分層抽樣與訓練集 StandardScaler 標準化。步驟 2：三組隨機種子（42, 43, 44）多模型訓練（LR, DT, RF）與驗證集最佳 $F_1$ 閾值搜尋（實驗 E1）。步驟 3：消融實驗驗證 class_weight='balanced' 與動態閾值貢獻（實驗 E2）。步驟 4：繪製多模型 ROC 曲線、混淆矩陣熱力圖與 SHAP 特徵歸因蜂群圖（實驗 E3）。步驟 5：儲存模型權重（chronic_models.pkl）並啟動 Gradio 互動式網頁評估系統（產生公開分享連結）。方式二：本地端 Python 執行Bash# 1. 下載專案
git clone [https://github.com/ju-ju-ru/-Early-Risk-Prediction-for-Chronic-Diseases-Using-Machine-Learning-Classifiers-.git](https://github.com/ju-ju-ru/-Early-Risk-Prediction-for-Chronic-Diseases-Using-Machine-Learning-Classifiers-.git)
cd -Early-Risk-Prediction-for-Chronic-Diseases-Using-Machine-Learning-Classifiers-

# 2. 安裝相依套件
pip install -r requirements.txt

# 3. 確認兩個 BRFSS 2015 CSV 資料集已放入專案根目錄後執行主程式
python main.py
📊 核心實驗結果摘要（3 組隨機種子平均 ± 標準差）糖尿病預測（陽性率 15.76%）：Random Forest 取得最佳綜合表現（$\text{F1-score} = 0.487 \pm 0.006$、$\text{ROC-AUC} = 0.821 \pm 0.004$、$\text{PR-AUC} = 0.451 \pm 0.010$）。心臟病預測（陽性率 9.42%）：Logistic Regression 整體鑑別力較佳（$\text{ROC-AUC} = 0.845 \pm 0.003$），Random Forest 於最佳預警閾值下取得最高陽性召回率（$\text{Recall} = 0.562$）。關鍵風險因子（SHAP 分析）：自覺整體健康（GenHlth）、高血壓（HighBP）、身體質量指數（BMI）與年齡（Age）。👥 團隊成員B11356014 吳韋臻B11356039 蔡乃如B11356041 黃昱琦B11356057 紀曼臻⚠️ 醫療免責聲明：本專案建置之模型與網頁原型系統僅供學術研究、健康管理與篩檢輔助參考，不能取代專業醫師之臨床診斷。
