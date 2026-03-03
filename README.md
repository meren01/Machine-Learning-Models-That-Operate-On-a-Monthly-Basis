# Monthly-Based Hybrid Wind Speed Prediction Models 🌪️

This repository contains a framework for training specialized "expert models" for wind speed prediction at 50m (WS50M). The system utilizes historical data from 2021-2024 to develop isolated models for specific months (December, January, and February), employing a hybrid approach that combines **Wavelet Transform (WT)**, **XGBoost**, and **LSTM** architectures.

## 🚀 Installation and Environment Setup

To ensure all dependencies are correctly installed, it is recommended to use a virtual environment. You can install the required Python packages using the following command:

```bash
pip install -r requirements.txt
Data Preparation
Ensure that the training dataset, Egitim_Seti_2021_2024_Birlesik.csv, is located in the root directory of the project.
 The script expects the following columns: MO (Month), DY (Day), HR (Hour), and WS50M (Wind Speed at 50m).
