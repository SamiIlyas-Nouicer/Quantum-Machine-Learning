# Quantum Machine Learning Exploration

A comprehensive exploration of quantum machine learning algorithms implemented as an interactive Streamlit application. This project was developed as part of a Master's thesis investigating the practical applications of quantum computing in machine learning tasks.

## Overview

This repository contains implementations and pre-trained models for three quantum machine learning algorithms:

- **QSVM** (Quantum Support Vector Machine)
- **VQC** (Variational Quantum Classifier)
- **QNN** (Quantum Neural Network)

The models have been trained and evaluated on seven diverse datasets, allowing for comprehensive testing and comparison of quantum machine learning approaches across different problem domains.

## Datasets

The project includes experiments on the following datasets:

1. **Iris** - Classic flower classification dataset
2. **Breast Cancer** - Binary classification for cancer diagnosis
3. **Diabetes** - Diabetes prediction dataset
4. **Heart Disease** - Cardiovascular disease prediction across 4 regional datasets:
   - Cleveland
   - Hungary
   - Switzerland
   - VA Long Beach
5. **Credit Card Fraud Detection** - Imbalanced dataset for fraud identification
6. **Wine** - Wine quality classification dataset

## Features

- Pre-trained quantum machine learning models ready for inference
- Interactive Streamlit web interface for easy model testing
- Comparative analysis across multiple datasets
- Visualization of model predictions and performance metrics

## Usage

Install required dependencies:
```bash
pip install -r requirements.txt
```

To run the Streamlit application:

```bash
streamlit run App.py
```

The application will open in your default web browser, allowing you to:
- Select different datasets
- Choose quantum machine learning algorithms
- Test pre-trained models on sample data
- View performance metrics and visualizations

## Technologies Used

- **Qiskit** - Quantum computing framework
- **Streamlit** - Web application framework
- **NumPy/Pandas** - Data manipulation
- **Scikit-learn** - Classical ML utilities and metrics
- **Matplotlib/Seaborn** - Visualization

## Research Context

This project is part of a Master's thesis exploring the capabilities and limitations of quantum machine learning algorithms. The work investigates:

- Performance comparison between quantum and classical approaches
- Scalability of quantum algorithms across different problem sizes
- Practical implementation challenges in quantum machine learning
- Dataset-specific characteristics that benefit from quantum approaches

## Authors

- Mohamed Amine DELIM
- Sami Ilyas NOUICER