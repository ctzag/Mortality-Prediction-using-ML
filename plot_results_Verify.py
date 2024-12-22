# -*- coding: utf-8 -*-
"""
Created on Mon Jun 15 18:30:58 2020

@author: ctzag
"""

# This script, is based on a python code from a blog. And I decided to run it
#in order to verify the plot results from my .py file named 'plot_results.py'.

# Loading libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy import interp
from sklearn.preprocessing import scale
from sklearn.metrics import roc_auc_score, classification_report, accuracy_score, roc_curve, confusion_matrix, average_precision_score, precision_recall_curve
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold, train_test_split
import itertools

import seaborn as sns
sns.set_style("ticks")
mpl.rcParams['axes.linewidth'] = 3 
mpl.rcParams['lines.linewidth'] = 2

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from sklearn.preprocessing import scale
import matplotlib as mpl

import pickle

mpl.rcParams['axes.linewidth'] = 3 
mpl.rcParams['lines.linewidth'] = 7


#%% Un-pickle saved data...
filename = 'csv_1_4_all_imbalanced'  #csv_1_4_all_imbalanced   or   csv_23_4_all_imbalanced
filename_for_saving_reasons = filename + '_MCruns_10'
infile = open(filename_for_saving_reasons,'rb')
new_dict = pickle.load(infile)
infile.close()

# Total number of CV folds during cross-validation below
CV_folds = new_dict[0]

# Monte Carlo runs
MC_runs = new_dict[1]

# Train/Test split ratio (initial/total dataset)
TrainTest_SplitRatio = new_dict[2]

# Threshold used to drop the columns that have more than a certain percentage of missing values
DropPerc_MissingVals = new_dict[3]

ShowMCplots = 0  # 1: if we want to keep plots during Monte-Carlo runs results, else 0: if we want to close the plots



#%%
# defining the lists
prs = []
aucs = []
prs_SMOTE = []
aucs_SMOTE = []
mean_recall = np.linspace(0, 1, 100)

plt.figure(figsize=(18 , 13))
i = 0
for MonteCarlo_i in range(0, MC_runs):
    # for train, test in cv.split(X, y):
    
    probas_ = new_dict[len(new_dict)-1]['RF_opt_PredictedProbabilities', MonteCarlo_i]
    probas__SMOTE = new_dict[len(new_dict)-1]['RF_opt_PredictedProbabilities_SMOTE', MonteCarlo_i]
    # probas_ = classifier.fit(X[train], y[train]).predict_proba(X[test])
    
    
    # Compute PR curve and area the curve
    y_test = new_dict[len(new_dict)-1]['Overall_Test_DataLabels', MonteCarlo_i]
    precision, recall, thresholds = precision_recall_curve(y_test.values, probas_[:, 1])
    precision_SMOTE, recall_SMOTE, thresholds_SMOTE = precision_recall_curve(y_test.values, probas__SMOTE[:, 1])
    # precision, recall, thresholds = precision_recall_curve(y[test], probas_[:, 1])
    
    prs.append(np.interp(mean_recall, precision, recall))
    prs_SMOTE.append(np.interp(mean_recall, precision_SMOTE, recall_SMOTE))
    # prs.append(interp(mean_recall, precision, recall))
    
    pr_auc = auc(recall, precision)
    pr_auc_SMOTE = auc(recall_SMOTE, precision_SMOTE)
    # pr_auc = auc(recall, precision)
    
    aucs.append(pr_auc)
    aucs_SMOTE.append(pr_auc_SMOTE)
    # aucs.append(pr_auc)
    
    plt.plot(recall, precision, lw=3, alpha=0.5, label='MC-run %d (AUCPR = %0.2f)' % (i+1, pr_auc))
    plt.plot(recall_SMOTE, precision_SMOTE, lw=3, alpha=0.5, label='MC-run %d, SMOTE (AUCPR = %0.2f)' % (i+1, pr_auc_SMOTE))
    i += 1

plt.plot([0, 1], [1, 0], linestyle='--', lw=3, color='k', label='Luck', alpha=.8)
mean_precision = np.mean(prs, axis=0)
mean_auc = auc(mean_recall, mean_precision)
std_auc = np.std(aucs)
mean_precision_SMOTE = np.mean(prs_SMOTE, axis=0)
mean_auc_SMOTE = auc(mean_recall, mean_precision_SMOTE)
std_auc_SMOTE = np.std(aucs_SMOTE)

plt.plot(mean_precision, mean_recall, color='navy',
         label=r'Mean (AUCPR = %0.3f $\pm$ %0.2f)' % (mean_auc, std_auc),
         lw=4)

plt.plot(mean_precision_SMOTE, mean_recall, color='red',
         label=r'Mean, SMOTE (AUCPR = %0.3f $\pm$ %0.2f)' % (mean_auc_SMOTE, std_auc_SMOTE),
         lw=4)

plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xlabel('Recall' ,  fontweight = "bold" , fontsize=30)
plt.ylabel('Precision',fontweight = "bold" , fontsize=30)
plt.tick_params(axis='both', which='major', labelsize=20)
plt.legend( prop={'size':10} , loc = 0)
plt.show()
