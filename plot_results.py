# -*- coding: utf-8 -*-
"""
Created on Sun Jun 14 15:43:13 2020

@author: ctzag
"""


# MIMIC data analysis: plots-------------------
import pandas as pd
import numpy as np

import missingno as msno
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import random

import pickle

from sklearn.model_selection import GridSearchCV, train_test_split, cross_val_score, cross_val_predict, StratifiedKFold, KFold
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score
from sklearn.metrics import f1_score, roc_curve, auc, precision_recall_curve, accuracy_score, average_precision_score
from sklearn.ensemble import RandomForestClassifier

from imblearn.pipeline import make_pipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import NearMiss
from imblearn.metrics import specificity_score

from sklearn.model_selection import ParameterGrid


#%%
plt.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "pgf.preamble": [
         r"\usepackage[utf8x]{inputenc}",
         r"\usepackage[T1]{fontenc}",
         r"\usepackage{cmbright}",
         ]
})

#%% Un-pickle saved data...
filename = 'csv_1_4_all_imbalanced_SMOTEonOverallTraining'  #csv_1_4_all_imbalanced   or   csv_23_4_all_imbalanced  
                                                                      # or csv_1_4_all_imbalanced_SMOTEonOverallTraining
                                                                      # or csv_23_4_all_imbalanced_SMOTEonOverallTraining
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
tprs = []
aucs = []
mean_fpr = np.linspace(0,1,100)
tprs_SMOTE = []
aucs_SMOTE = []
mean_fpr_SMOTE = np.linspace(0,1,100)

PR_prs = []
PR_aucs = []
PR_mean_recall = np.linspace(0, 1, 100)
PR_prs_SMOTE = []
PR_aucs_SMOTE = []
PR_mean_recall_SMOTE = np.linspace(0, 1, 100)

y_real = []
precision_array = []
y_proba = []
precision_array_SMOTE = []
y_proba_SMOTE = []
for MonteCarlo_i in range(0, MC_runs):
    #------------------ Load parameters needed for plotting purposes ----------
    fpr = new_dict[len(new_dict)-1]['FPR_MC', MonteCarlo_i]
    tpr = new_dict[len(new_dict)-1]['TPR_MC', MonteCarlo_i]
    roc_auc = auc(fpr, tpr)
    
    rf_opt_pred_prob = new_dict[len(new_dict)-1]['RF_opt_PredictedProbabilities', MonteCarlo_i]
    Test_CM = new_dict[len(new_dict)-1]['TEST_Conf_matrix', MonteCarlo_i]
    
    fpr_SMOTE = new_dict[len(new_dict)-1]['FPR_MC_smote', MonteCarlo_i]
    tpr_SMOTE = new_dict[len(new_dict)-1]['TPR_MC_smote', MonteCarlo_i]
    roc_auc_SMOTE = auc(fpr_SMOTE, tpr_SMOTE)
    
    rf_opt_pred_prob_SMOTE = new_dict[len(new_dict)-1]['RF_opt_PredictedProbabilities_SMOTE', MonteCarlo_i]
    
    Test_CM_SMOTE = new_dict[len(new_dict)-1]['TEST_Conf_matrix_SMOTE', MonteCarlo_i]
    
    
    #-------------- Plot ROC curves -------------------------------------------
    fig = plt.figure()
    lw = 2
    plt.plot(fpr, tpr, lw=lw, label='ROC (area = %0.2f)' % (roc_auc))
    pred_vals = np.zeros(rf_opt_pred_prob.shape[0])
    for r in range(rf_opt_pred_prob.shape[0]):
        if rf_opt_pred_prob[r,0] > rf_opt_pred_prob[r,1]:
            pred_vals[r] = 0
        elif rf_opt_pred_prob[r,0] < rf_opt_pred_prob[r,1]:
            pred_vals[r] = 1
    
    plt.plot(fpr_SMOTE, tpr_SMOTE, lw=lw, color='r', linestyle='-', label='ROC: SMOTE (area = %0.2f)' % (roc_auc_SMOTE))
    pred_vals_SMOTE = np.zeros(rf_opt_pred_prob_SMOTE.shape[0])
    for r in range(rf_opt_pred_prob_SMOTE.shape[0]):
        if rf_opt_pred_prob_SMOTE[r,0] > rf_opt_pred_prob_SMOTE[r,1]:
            pred_vals_SMOTE[r] = 0
        elif rf_opt_pred_prob_SMOTE[r,0] < rf_opt_pred_prob_SMOTE[r,1]:
            pred_vals_SMOTE[r] = 1
    
    plt.plot([0, 1], [0, 1], linestyle='--', lw=lw, color='k',
             label='No Skill')
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC curves')
    plt.legend(loc="lower right")
    plt.show()
    if ShowMCplots == 0:
        plt.close()
    
    
    #-------------- Plot Precision-Recall curves ------------------------------
    RF_fitted_opt = new_dict[len(new_dict)-1]['RF_fitted_opt', MonteCarlo_i]
    RF_fitted_opt_SMOTE = new_dict[len(new_dict)-1]['RF_fitted_opt_SMOTE', MonteCarlo_i]
    X_test = new_dict[len(new_dict)-1]['Overall_Test_Data', MonteCarlo_i]
    y_test = new_dict[len(new_dict)-1]['Overall_Test_DataLabels', MonteCarlo_i]
    
    
    # predict probabilities
    lr_probs = rf_opt_pred_prob
    lr_probs_SMOTE = rf_opt_pred_prob_SMOTE
    
    # keep probabilities for the positive outcome only
    lr_probs = lr_probs[:, 1]
    lr_probs_SMOTE = lr_probs_SMOTE[:, 1]
    
    # predict class values
    yhat = RF_fitted_opt.predict(X_test.values)
    lr_precision, lr_recall, _ = precision_recall_curve(y_test.values, lr_probs)
    lr_f1, lr_auc = f1_score(y_test.values, yhat), auc(lr_recall, lr_precision)
    averagePrecision = average_precision_score(y_test.values, lr_probs)
    
    
    yhat_SMOTE = RF_fitted_opt_SMOTE.predict(X_test.values)
    lr_precision_SMOTE, lr_recall_SMOTE, _ = precision_recall_curve(y_test.values, lr_probs_SMOTE)
    lr_f1_SMOTE, lr_auc_SMOTE = f1_score(y_test.values, yhat_SMOTE), auc(lr_recall_SMOTE, lr_precision_SMOTE)
    averagePrecision_SMOTE = average_precision_score(y_test.values, lr_probs_SMOTE)
    
    # summarize scores
    print('Random Forest: f1=%.3f auc=%.3f' % (lr_f1, lr_auc))
    print('Random Forest -- SMOTE: f1=%.3f auc=%.3f' % (lr_f1_SMOTE, lr_auc_SMOTE))
    
    # plot the precision-recall curves
    no_skill = len(y_test.values[y_test.values==1]) / len(y_test.values)
    plt.figure()
    plt.plot([0, 1], [no_skill, no_skill], linestyle='--', color='k', label='No Skill')
    plt.plot(lr_recall, lr_precision, color='b', label='RF (AP = %0.2f)' % (averagePrecision))
    plt.plot(lr_recall_SMOTE, lr_precision_SMOTE, '-r', label='RF: SMOTE (AP = %0.2f)' % (averagePrecision_SMOTE))
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall curves')
    plt.legend(loc='best')
    plt.show()
    if ShowMCplots == 0:
        plt.close()
    
    #------------------------ average values ---------------- 
    tprs.append(np.interp(mean_fpr, fpr, tpr))
    roc_auc = auc(fpr, tpr)
    aucs.append(roc_auc)
    
    tprs_SMOTE.append(np.interp(mean_fpr_SMOTE, fpr_SMOTE, tpr_SMOTE))
    roc_auc_SMOTE = auc(fpr_SMOTE, tpr_SMOTE)
    aucs_SMOTE.append(roc_auc_SMOTE)
    
    
    # Compute PR curve and area the curve------------------
    lr_precision, lr_recall, _ = precision_recall_curve(y_test.values, lr_probs)
    PR_prs.append(np.interp(PR_mean_recall, lr_precision, lr_recall))
    pr_auc = auc(lr_recall, lr_precision)
    PR_aucs.append(pr_auc)
    
    lr_precision_SMOTE, lr_recall_SMOTE, _ = precision_recall_curve(y_test.values, lr_probs_SMOTE)
    PR_prs_SMOTE.append(np.interp(PR_mean_recall_SMOTE, lr_precision_SMOTE, lr_recall_SMOTE))
    pr_auc_SMOTE = auc(lr_recall_SMOTE, lr_precision_SMOTE)
    PR_aucs_SMOTE.append(pr_auc_SMOTE)
    
    
    #--- used to compute below, the mean PR curves------------------
    y_real.append(y_test.values)
    
    y_proba.append(lr_probs)
    lr_precision, lr_recall = lr_precision[::-1], lr_recall[::-1]  # reverse order of results
    precision_array = np.interp(PR_mean_recall, lr_recall, lr_precision)
    
    y_proba_SMOTE.append(lr_probs_SMOTE)
    lr_precision_SMOTE, lr_recall_SMOTE = lr_precision_SMOTE[::-1], lr_recall_SMOTE[::-1]  # reverse order of results
    precision_array_SMOTE = np.interp(PR_mean_recall_SMOTE, lr_recall_SMOTE, lr_precision_SMOTE)


#%%
#----------------------- mean ROC curves --------------------------------------
std_auc = np.std(aucs)
std_auc_SMOTE = np.std(aucs_SMOTE)


fig, ax = plt.subplots()
ax.plot([0,1],[0,1],linestyle = '--',lw = 2,color = 'black')
mean_tpr = np.mean(tprs, axis=0)
mean_auc = auc(mean_fpr, mean_tpr)

mean_tpr_SMOTE = np.mean(tprs_SMOTE, axis=0)
mean_auc_SMOTE = auc(mean_fpr_SMOTE, mean_tpr_SMOTE)

ax.plot(mean_fpr, mean_tpr, color='b',
        label=r'Mean ROC (AUC = %0.2f $\pm$ %0.2f)' % (mean_auc, std_auc),
        lw=2, alpha=.8)

ax.plot(mean_fpr_SMOTE, mean_tpr_SMOTE, color='r', linestyle='-',
        label=r'Mean ROC: SMOTE (AUC = %0.2f $\pm$ %0.2f)' % (mean_auc_SMOTE, std_auc_SMOTE),
        lw=2, alpha=.8)


####
std_tpr = np.std(tprs, axis=0)
tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
ax.fill_between(mean_fpr, tprs_lower, tprs_upper, color='blue', alpha=.1)
                # label=r'$\pm$ 1 std. dev.')

std_tpr_SMOTE = np.std(tprs_SMOTE, axis=0)
tprs_upper_SMOTE = np.minimum(mean_tpr_SMOTE + std_tpr_SMOTE, 1)
tprs_lower_SMOTE = np.maximum(mean_tpr_SMOTE - std_tpr_SMOTE, 0)
ax.fill_between(mean_fpr_SMOTE, tprs_lower_SMOTE, tprs_upper_SMOTE, color='red', alpha=.1)
                # label=r'$\pm$ 1 std. dev.')
#############




ax.plot([0, 1], [0, 1], linestyle='--', lw=lw, color='k')#,label='No Skill')
plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xlabel('FPR (False Positive rate)', fontsize=9)    #('1-Specificity', fontsize=13)
plt.ylabel('TPR (True Positive rate)', fontsize=9)    #('Sensitivity', fontsize=13)
plt.title('ROC curves for early mortality', fontsize=11)
ax.legend(loc='best')
plt.show()

filename_save = 'ROC_Dataset_' + filename + '.pdf'
plt.savefig(filename_save)


#%%
#----------------------- mean PR curves ---------------------------------------
PR_mean_precision = np.mean(PR_prs, axis=0)
PR_mean_auc = auc(PR_mean_recall, PR_mean_precision)
PR_std_auc = np.std(PR_aucs)

PR_mean_precision_SMOTE = np.mean(PR_prs_SMOTE, axis=0)
PR_mean_auc_SMOTE = auc(PR_mean_recall_SMOTE, PR_mean_precision_SMOTE)
PR_std_auc_SMOTE = np.std(PR_aucs_SMOTE)


no_skill = len(y_test.values[y_test.values==1]) / len(y_test.values)
fig, ax = plt.subplots()
ax.plot([0, 1], [no_skill, no_skill], linestyle='--', color='k')#, label='No Skill')

plt.plot(PR_mean_precision, PR_mean_recall, color='b',
        label=r'Mean PR (AUC-PR = %0.2f $\pm$ %0.2f)' % (PR_mean_auc, PR_std_auc),
        lw=2, alpha=.8)

ax.plot(PR_mean_precision_SMOTE, PR_mean_recall_SMOTE, color='r',
        label=r'Mean PR: SMOTE (AUC-PR = %0.2f $\pm$ %0.2f)' % (PR_mean_auc_SMOTE, PR_std_auc_SMOTE),
        lw=2, alpha=.8)


####
y_real = np.concatenate(y_real)

y_proba = np.concatenate(y_proba)
prec, rec, _ = precision_recall_curve(y_real, y_proba)
lab = 'Overall AUC=%.4f' % (auc(rec, prec))
mean_precision = np.mean(precision_array)
std_precision = np.std(precision_array)
plt.fill_between(rec, prec + std_precision, prec-std_precision, color='b', alpha=.1)
                 # label=r'$\pm$ 1 std. dev.')
plt.show()

y_proba_SMOTE = np.concatenate(y_proba_SMOTE)
prec_SMOTE, rec_SMOTE, _ = precision_recall_curve(y_real, y_proba_SMOTE)
lab_SMOTE = 'Overall AUC=%.4f' % (auc(rec_SMOTE, prec_SMOTE))
mean_precision_SMOTE = np.mean(precision_array_SMOTE)
std_precision_SMOTE = np.std(precision_array_SMOTE)
plt.fill_between(rec_SMOTE, prec_SMOTE+std_precision_SMOTE, prec_SMOTE-std_precision_SMOTE, color='r', alpha=.1)
                 # label=r'$\pm$ 1 std. dev.')
plt.show()

# std_tpr = np.std(tprs, axis=0)
# tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
# tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
# ax.fill_between(mean_fpr, tprs_lower, tprs_upper, color='blue', alpha=.1,
#                 label=r'$\pm$ 1 std. dev.')

# std_tpr_SMOTE = np.std(tprs_SMOTE, axis=0)
# tprs_upper_SMOTE = np.minimum(mean_tpr_SMOTE + std_tpr_SMOTE, 1)
# tprs_lower_SMOTE = np.maximum(mean_tpr_SMOTE - std_tpr_SMOTE, 0)
# ax.fill_between(mean_fpr_SMOTE, tprs_lower_SMOTE, tprs_upper_SMOTE, color='red', alpha=.1,
#                 label=r'$\pm$ 1 std. dev.')
#############


plt.xlim([-0.05, 1.05])
plt.ylim([-0.05, 1.05])
plt.xlabel('Recall', fontsize=9)
plt.ylabel('Precision', fontsize=9)
plt.title('Precision-Recall curves for early mortality', fontsize=11)
ax.legend(loc='lower left') #(loc='best')
plt.show()

filename_save = 'PR_Dataset_' + filename + '.pdf'
plt.savefig(filename_save)

