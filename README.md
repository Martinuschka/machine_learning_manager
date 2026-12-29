# machine_learning_manager

This Python script evaluates different machine learning algorithms using data provided in a CSV file. The data is visualized with histograms, scatter matrices, and tables. Each of the eight algorithms runs in a separate process or thread. The results are presented as diagrams for both classification and regression tasks. The graphical user interface is implemented using Tkinter.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python main.py
```

## csv requirements
- UTF8
- comma delimiter
- dot for decimal seperator

## algorithms
- LR, LogisticRegression
- LDA, LinearDiscriminantAnalysis
- KNN, KNeighborsClassifier
- GBC, GradientBoostingClassifier
- DT, DecisionTreeClassifier
- RF, RandomForestClassifier
- NB, GaussianNB
- SVM, SVC (SupportVectorClassifier)

## screenshot

![gui_screenshot](screenshots/mlm_gui_crop.png)
