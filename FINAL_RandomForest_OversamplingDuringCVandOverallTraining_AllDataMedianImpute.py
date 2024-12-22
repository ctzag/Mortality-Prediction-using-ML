# -*- coding: utf-8 -*-
"""
Created on Thu Jun 18 15:49:59 2020

@author: ctzag
"""

# This script is the same as
#FINAL_RandomForest_OversamplingDuringCV_AllDataMedianImpute
#But, here we perform oversampling (SMOTE) on the overall training set, after the
#hyper-parameter tuning and cross-validation.
#hile in FINAL_RandomForest_OversamplingDuringCV_AllDataMedianImpute
#we don't perform oversampling (SMOTE) on the overal training set

# MIMIC data analysis
import pandas as pd
import datetime
import numpy as np
import datetime # DO NOT CHANGE THIS! WE NEED datetime.datetime and datetime.timedelta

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
# During k-Fold cross-validation, we perform a random-forest training, and thus comparison
# between oversampled (with SMOTE method) and not-oversampled data in order to indicate
# the potential improvement in terms of evaluation results on the TEST dataset when
# using oversampling during cross-validation.

# It is important to notice here that during every Monte-Carlo run, we use a different
# random seed, which is the same for oversampled CV and not-oversampled CV in order
# to have comparable results.



#%%
# Random seed is set as fixed number towards reproducing the same results if re-running the experiments
#random_seed = 63445  #<---!! WE SHOULD CHANGE THIS DURING MONTE-CARLO RUNS TO PRODUCE PURELY RANDOM NUMBERS

#===============================================================================
# Impute all data (categorical, boolean, numerical) based on median imputation
# ImputeAllDataType = 'median'
#===============================================================================

# Total number of CV folds during cross-validation below
CV_folds = 5

# Monte Carlo runs
MC_runs = 10

# Train/Test split ratio (initial/total dataset)
TrainTest_SplitRatio = 0.25

# Threshold used to drop the columns that have more than a certain percentage of missing values
DropPerc_MissingVals = 50

# Read .csv file for further analysis -----------------------------------------
filename = 'csv_23_4_all_imbalanced'  #csv_1_4_all_imbalanced   or   csv_23_4_all_imbalanced
mimic = pd.read_csv(filename + '.csv')
print("shape of MIMIC is {}".format(mimic.shape))
mimic_type_per_column = mimic.dtypes

filename_for_saving_reasons = filename + '_MCruns_ToyExample'



#%% Replace all occurrences of "Not Available" with numpy not a number ========
mimic = mimic.replace({'Not Available': np.nan})

# Count the number of times each unique value appears in column CLASS
c1 = pd.value_counts(mimic['CLASS'])
print('*********** MIMIC CLASS types ***********')
print(c1)

print('*********** MIMIC data types ***********')
print(mimic.info())


#%% Calculate missing values in each dataset column ===========================
from missing_values_table import miss_val_tbl

# Contains two columns: [1] total missing values, [2] % of missing values
MissValsTable = miss_val_tbl(mimic)

# Type of each column/feature
cols_type_mimic = mimic.dtypes

MissValsTable = pd.concat([MissValsTable, cols_type_mimic], axis=1)

# Contains three columns: [1] total missing values, [2] % of missing values, [3] type of each column/feature
MissValsTable.columns = ['missing_values', 'perc_miss_vals', 'data_type']

sorted_MissValsTable = MissValsTable.sort_values('missing_values', ascending=False)
plt.figure()
plt.plot(sorted_MissValsTable['missing_values'].to_numpy())
plt.title('(sorted) missing values per column in MIMIC')

# Get the columns with > DropPerc_MissingVals% missing values
missing_columns = list(MissValsTable[MissValsTable['perc_miss_vals'] > DropPerc_MissingVals].index)
print('*********** --- ***********')
print('****** according to the', DropPerc_MissingVals, 'percent thresholding, we will remove %d columns.' % len(missing_columns), '******')

# Drop the columns that have more than DropPerc_MissingVals% percent of missing values
mimic_dropped = mimic.drop(columns = list(missing_columns))

# Contains two columns: [1] total missing values, [2] % of missing values
MissValsTable_dropped = miss_val_tbl(mimic_dropped)
cols_type_mimic_dropped = mimic_dropped.dtypes

MissValsTable_dropped = pd.concat([MissValsTable_dropped, cols_type_mimic_dropped], axis=1)
MissValsTable_dropped.columns = ['missing_values', 'perc_miss_vals', 'data_type']

sorted_MissValsTable_dropped = MissValsTable_dropped.sort_values('missing_values', ascending=False)


#%% Missing data imputation ===================================================
# The elements of CLASS become as: minority class--> 1,  majority class--> 0
mimic_dropped['CLASS'] = pd.factorize(mimic_dropped['CLASS'])[0]

# Impute every column with missing values with the median column value
mimic_dropped_imputed = mimic_dropped.apply(lambda x: x.fillna(x.median()),axis=0)

# Replace True/False booleab values with 1/0
mimic_dropped_imputed = mimic_dropped_imputed.applymap(lambda x: 1 if x == True else x)
X_df_1 = mimic_dropped_imputed.applymap(lambda x: 0 if x == False else x)

# Drop ID column since it does not provide any meaningful information
X_df_1 = X_df_1.drop(columns=['ID'])

MissValsTable_X_df_1 = miss_val_tbl(X_df_1)


#%% Features Scaling ==========================================================
# No features scaling. Random Forests are based on tree partitioning algorithms.
#As such, there is no analogue to a coefficient one obtain in general regression
#strategies, which would depend on the units of the independent variables. Instead,
#one obtain a collection of partition rules, basically a decision given a threshold,
#and this should not change with scaling. In other words, the trees only see ranks
#in the features.
# Basically, any monotonic transformation of your data should not change the forest
#at all (in the most common implementations).
# Also, decision trees are usually robust to numerical instabilities that sometimes
#impair convergence and precision in other algorithms.



#%% First, use default ML hyperparameters values
from imblearn.over_sampling import SMOTE
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
#from museotoolbox.charts import PlotConfusionMatrix

# Total training data
X = (X_df_1.loc[:, X_df_1.columns != 'CLASS'])

# Target/labels array
y = (X_df_1.loc[:, X_df_1.columns == 'CLASS'])


MonteCarloRuns_dict = {
          'F1': [],
          'Precision': [],
          'Recall': [],
          'Specificity': [],
          'Accuracy': [],
          'Conf_matrix': [],
          'F1_SMOTE': [],
          'Precision_SMOTE': [],
          'Recall_SMOTE': [],
          'Specificity_SMOTE': [],
          'Accuracy_SMOTE': [],
          'Conf_matrix_SMOTE': [],
          
          'TEST_Conf_matrix': [],
          'TEST_Conf_matrix_SMOTE': [],
          
          'RandomForestOptimum_params': [],
          'RF_opt_model': [],
          'RF_opt_PredictedProbabilities': [],
          'RandomForestOptimum_params_SMOTE': [],
          'RF_opt_model_SMOTE': [],
          'RF_opt_PredictedProbabilities_SMOTE': [],
          
          'RF_fitted_opt': [],
          'RF_fitted_opt_SMOTE': [],
          
          'FPR_MC': [],
          'TPR_MC': [],
          'Thresholds_MC': [],
          'FPR_MC_smote': [],
          'TPR_MC_smote': [],
          'Thresholds_MC_smote': [],
          
          'GeneratedRandomNumbersForReproducibility': [],
          'MC_test_accuracy': [],
          'MC_test_specificity': [],
          'MC_test_recall': [],
          'MC_test_precision': [],
          'MC_test_f1': [],
          'MC_test_ConfMat': [],          
          'MC_test_accuracy_SMOTE': [],
          'MC_test_specificity_SMOTE': [],
          'MC_test_recall_SMOTE': [],
          'MC_test_precision_SMOTE':[],
          'MC_test_f1_SMOTE': [],
          'MC_test_ConfMat_SMOTE': [],
          
          'Overall_Test_DataLabels': [],
          'Overall_Training_DataLabels': [],
          
          'Overall_Training_DataLabels_SMOTE': [],
          'Overall_Test_Data': [],
          }


for MonteCarlo_i in range(0, MC_runs):
    cross_val_f1_score_lst = []
    cross_val_precision_lst = []
    cross_val_recall_lst = []
    cross_val_specificity_lst = []
    cross_val_accuracy_lst = []
    cross_val_ConfMatrix_lst = []
    
    cross_val_f1_score_lst_SMOTE = []
    cross_val_precision_lst_SMOTE = []
    cross_val_recall_lst_SMOTE = []
    cross_val_specificity_lst_SMOTE = []
    cross_val_accuracy_lst_SMOTE = []
    cross_val_ConfMatrix_lst_SMOTE = []
    
    
    random_seed = random.randint(1,100000000)
    MonteCarloRuns_dict['GeneratedRandomNumbersForReproducibility', MonteCarlo_i] = random_seed
    ###############################################################################
    # NOTES: shuffle here is True
    X_train1, X_test, y_train1, y_test = train_test_split(X, y,
                                                          shuffle=True,
                                                          stratify=y,
                                                          test_size=TrainTest_SplitRatio,
                                                          random_state=random_seed)
    MonteCarloRuns_dict['Overall_Training_DataLabels', MonteCarlo_i] = y_train1
    MonteCarloRuns_dict['Overall_Test_DataLabels', MonteCarlo_i] = y_test
    MonteCarloRuns_dict['Overall_Test_Data', MonteCarlo_i] = X_test
    
    
    print('**************** ----- ****************')
    print("shape of Training Data is {}".format(X_train1.shape))
    print("shape of Test Data is {}".format(X_test.shape))
    print("shape of Training Data Labels is {}".format(y_train1.shape))
    print("shape of Testing Data Labels is {}".format(y_test.shape))
    
    print('Missing values in training data: ', np.sum(np.sum(np.isnan(X_train1))))
    print('Missing values in testing data:  ', np.sum(np.sum(np.isnan(X_test))))
    
    # Make sure all values are finite
    print(np.where(~np.isfinite(X_train1)))
    print(np.where(~np.isfinite(X_test)))

    print('*************** training/test classes distribution ***************')
    print('Training \n', pd.value_counts(y_train1['CLASS']))
    print('Test \n', pd.value_counts(y_test['CLASS']))
    

    kf = StratifiedKFold(n_splits=CV_folds,
                         shuffle=True,
                         random_state=random_seed
                         )
    
    
    # Create the parameter grid
    pm_grid = {
        'n_estimators':      [10, 25, 50, 100],
        'max_features':      ['auto', 'sqrt', 'log2'],
        'max_depth':         [10, 20, 30, 40],
        'min_samples_split': [5, 10, 15, 20],
        'min_samples_leaf':  [2, 5, 10, 15]
    }
    param_grid = ParameterGrid(pm_grid)
    
    
    print('************************* Monte Carlo Run====> ', MonteCarlo_i)
    ParamRun = 1
    
    Mean_CV_F1 = []
    Mean_CV_Precision = []
    Mean_CV_Recall = []
    Mean_CV_Specificity = []
    Mean_CV_Accuracy = []
    Sum_CV_ConfMat = []
    
    Mean_CV_F1_SMOTE = []
    Mean_CV_Precision_SMOTE = []
    Mean_CV_Recall_SMOTE = []
    Mean_CV_Specificity_SMOTE = []
    Mean_CV_Accuracy_SMOTE = []
    Sum_CV_ConfMat_SMOTE = []
    for params in param_grid:
        # print(params)
        print('*************** Current Parameters Combination Run====> ', ParamRun, ' ====Total: ', len(param_grid))
    
        fld = 1
        for train_index_ls, validation_index_ls in kf.split(X_train1.values, y_train1.values):
            # keeping validation set apart and oversampling in each iteration using SMOTE
            train, validation = X_train1.iloc[train_index_ls], X_train1.iloc[validation_index_ls]
            target_train, target_val = y_train1.iloc[train_index_ls], y_train1.iloc[validation_index_ls]
            
            # print('*********** current CV fold--> ', fld)
            t0 = pd.value_counts(target_train['CLASS'])[0]
            t1 = pd.value_counts(target_train['CLASS'])[1]
            # print(t0/(t0+t1), 'CV fold TRAIN ratio CLASS 0')
            # print(t1/(t0+t1), 'CV fold TRAIN ratio CLASS 1')
            
            v0 = pd.value_counts(target_val['CLASS'])[0]
            v1 = pd.value_counts(target_val['CLASS'])[1]
            # print(v0/(v0+v1), 'CV fold VALIDATION ratio CLASS 0')
            # print(v1/(v0+v1), 'CV fold VALIDATION ratio CLASS 1')
            
            #----- Oversampling: SMOTE -------------------------
            sm = SMOTE(random_state=random_seed)
            X_train_SMOTE, y_train_SMOTE = sm.fit_sample(train, target_train)
            
            #----- no oversampling training/validation data ----
            X_train = train
            y_train = target_train
            
            
            # print('*********** CV training dataset size after re-sampling ***********')
            # print(X_train_res.shape, y_train_res.shape)
            
            # # Prints-------------
            # print("Before OverSampling, number of training labels '1': {}".format(sum(target_train.values == 1))) 
            # print("Before OverSampling, number of training labels '0': {} \n".format(sum(target_train.values == 0)))
            
            # print('After OverSampling, the shape of training data matrix X: {}'.format(X_train_res.shape))
            # print('After OverSampling, the shape of training data labels y: {} \n'.format(y_train_res.shape))
            
            # print("After OverSampling, number of training labels '1': {}".format(sum(y_train_res.values == 1)))
            # print("After OverSampling, number of training labels '0': {}".format(sum(y_train_res.values == 0)))
            # #--------------------
        
        
            #%% Random Forest training/validation
            rf = RandomForestClassifier(**params, n_jobs=-1)
            
            #----- RF on not-oversampled CV training data ---------------------
            rf.fit(X_train, y_train.values.ravel())
            validation_preds = rf.predict(validation)  # testing on one fold of validation set
            
            cross_val_accuracy_lst.append(accuracy_score(target_val, validation_preds))
            cross_val_specificity_lst.append(specificity_score(target_val, validation_preds))
            cross_val_recall_lst.append(recall_score(target_val, validation_preds))
            cross_val_precision_lst.append(precision_score(target_val, validation_preds))
            cross_val_f1_score_lst.append(f1_score(target_val, validation_preds))
            
            cm = confusion_matrix(target_val, validation_preds)
            cross_val_ConfMatrix_lst.append(cm)
            
            #----- RF on oversampled CV training data -------------------------
            rf.fit(X_train_SMOTE, y_train_SMOTE.values.ravel())
            validation_preds_SMOTE = rf.predict(validation)  # testing on one fold of validation set
            
            cross_val_accuracy_lst_SMOTE.append(accuracy_score(target_val, validation_preds_SMOTE))
            cross_val_specificity_lst_SMOTE.append(specificity_score(target_val, validation_preds_SMOTE))
            cross_val_recall_lst_SMOTE.append(recall_score(target_val, validation_preds_SMOTE))
            cross_val_precision_lst_SMOTE.append(precision_score(target_val, validation_preds_SMOTE))
            cross_val_f1_score_lst_SMOTE.append(f1_score(target_val, validation_preds_SMOTE))
            
            cm_SMOTE = confusion_matrix(target_val, validation_preds_SMOTE)
            cross_val_ConfMatrix_lst_SMOTE.append(cm_SMOTE)
            
            fld += 1  # for train_index_ls, validation_index_ls in kf.split(X_train1.values, y_train1.values)
            
        #----- save mean CV results of not-overasmpling method
        Mean_CV_F1.append(np.mean(cross_val_f1_score_lst))
        Mean_CV_Precision.append(np.mean(cross_val_precision_lst))
        Mean_CV_Recall.append(np.mean(cross_val_recall_lst))
        Mean_CV_Specificity.append(np.mean(cross_val_specificity_lst))
        Mean_CV_Accuracy.append(np.mean(cross_val_accuracy_lst))
        Sum_CV_ConfMat.append(np.sum(np.array(cross_val_ConfMatrix_lst), 0))
        
        #----- save mean CV results of overasmpling method
        Mean_CV_F1_SMOTE.append(np.mean(cross_val_f1_score_lst_SMOTE))
        Mean_CV_Precision_SMOTE.append(np.mean(cross_val_precision_lst_SMOTE))
        Mean_CV_Recall_SMOTE.append(np.mean(cross_val_recall_lst_SMOTE))
        Mean_CV_Specificity_SMOTE.append(np.mean(cross_val_specificity_lst_SMOTE))
        Mean_CV_Accuracy_SMOTE.append(np.mean(cross_val_accuracy_lst_SMOTE))
        Sum_CV_ConfMat_SMOTE.append(np.sum(np.array(cross_val_ConfMatrix_lst_SMOTE), 0))
        
        ParamRun  += 1  # for params in param_grid
        
    #----- save the mean CV results of not-oversampling to the dictionary struct -----
    MonteCarloRuns_dict['F1', MonteCarlo_i] = Mean_CV_F1
    MonteCarloRuns_dict['Precision', MonteCarlo_i] = Mean_CV_Precision
    MonteCarloRuns_dict['Recall', MonteCarlo_i] = Mean_CV_Recall
    MonteCarloRuns_dict['Specificity', MonteCarlo_i] = Mean_CV_Specificity
    MonteCarloRuns_dict['Accuracy', MonteCarlo_i] = Mean_CV_Accuracy
    MonteCarloRuns_dict['Conf_matrix', MonteCarlo_i] = Sum_CV_ConfMat
    
    #----- save the mean CV results of oversampling to the dictionary struct -----
    MonteCarloRuns_dict['F1_SMOTE', MonteCarlo_i] = Mean_CV_F1_SMOTE
    MonteCarloRuns_dict['Precision_SMOTE', MonteCarlo_i] = Mean_CV_Precision_SMOTE
    MonteCarloRuns_dict['Recall_SMOTE', MonteCarlo_i] = Mean_CV_Recall_SMOTE
    MonteCarloRuns_dict['Specificity_SMOTE', MonteCarlo_i] = Mean_CV_Specificity_SMOTE
    MonteCarloRuns_dict['Accuracy_SMOTE', MonteCarlo_i] = Mean_CV_Accuracy_SMOTE
    MonteCarloRuns_dict['Conf_matrix_SMOTE', MonteCarlo_i] = Sum_CV_ConfMat_SMOTE
    
        
    # Find the best CV model parameters based on the maximum F1 score
    BestIndex = np.where(MonteCarloRuns_dict['F1', MonteCarlo_i] == np.amax(MonteCarloRuns_dict['F1', MonteCarlo_i]))
    BestIndex_SMOTE = np.where(MonteCarloRuns_dict['F1_SMOTE', MonteCarlo_i] == np.amax(MonteCarloRuns_dict['F1_SMOTE', MonteCarlo_i]))
    
    # Best model parameters combination----> not-oversampling case
    RFopt_params = param_grid[int(BestIndex[0])]
    rf_opt = RandomForestClassifier(**RFopt_params, n_jobs=-1)
    RF_fitted_opt = rf_opt.fit(X_train1, (y_train1.values).ravel())
    rf_opt_pred_prob = RF_fitted_opt.predict_proba(X_test.values)
    
    
    # Best model parameters combination----> oversampling case
    RFopt_params_SMOTE = param_grid[int(BestIndex_SMOTE[0])]
    
        #----- Do oversampling on overall training set: SMOTE -------------------------
    sm = SMOTE(random_state=random_seed)
    X_train_SMOTE, y_train_SMOTE = sm.fit_sample(X_train1, (y_train1.values).ravel())
    rf_opt_SMOTE = RandomForestClassifier(**RFopt_params_SMOTE, n_jobs=-1)
    RF_fitted_opt_SMOTE = rf_opt_SMOTE.fit(X_train_SMOTE, (y_train_SMOTE.values).ravel())
    rf_opt_pred_prob_SMOTE = RF_fitted_opt_SMOTE.predict_proba(X_test.values)
    
    MonteCarloRuns_dict['Overall_Training_DataLabels_SMOTE', MonteCarlo_i] = y_train_SMOTE
    
    
    #----------- Evaluation metrics on testing data
    Test_preds = RF_fitted_opt.predict(X_test)        
    MonteCarloRuns_dict['MC_test_accuracy'].append(accuracy_score(y_test, Test_preds))
    MonteCarloRuns_dict['MC_test_specificity'].append(specificity_score(y_test, Test_preds))
    MonteCarloRuns_dict['MC_test_recall'].append(recall_score(y_test, Test_preds))
    MonteCarloRuns_dict['MC_test_precision'].append(precision_score(y_test, Test_preds))
    MonteCarloRuns_dict['MC_test_f1'].append(f1_score(y_test, Test_preds))
    MonteCarloRuns_dict['MC_test_ConfMat'].append(confusion_matrix(y_test, Test_preds))
    
    Test_preds_SMOTE = RF_fitted_opt_SMOTE.predict(X_test)
    MonteCarloRuns_dict['MC_test_accuracy_SMOTE'].append(accuracy_score(y_test, Test_preds_SMOTE))
    MonteCarloRuns_dict['MC_test_specificity_SMOTE'].append(specificity_score(y_test, Test_preds_SMOTE))
    MonteCarloRuns_dict['MC_test_recall_SMOTE'].append(recall_score(y_test, Test_preds_SMOTE))
    MonteCarloRuns_dict['MC_test_precision_SMOTE'].append(precision_score(y_test, Test_preds_SMOTE))
    MonteCarloRuns_dict['MC_test_f1_SMOTE'].append(f1_score(y_test, Test_preds_SMOTE))
    MonteCarloRuns_dict['MC_test_ConfMat_SMOTE'].append(confusion_matrix(y_test, Test_preds_SMOTE))


    #-------------- Save RFopt_Params and rf_opt -----------------------------
    MonteCarloRuns_dict['RandomForestOptimum_params', MonteCarlo_i] = RFopt_params        
    MonteCarloRuns_dict['RF_opt_model', MonteCarlo_i] = rf_opt
    MonteCarloRuns_dict['RF_opt_PredictedProbabilities', MonteCarlo_i] = rf_opt_pred_prob
    MonteCarloRuns_dict['RF_fitted_opt', MonteCarlo_i] = RF_fitted_opt
    
    fpr, tpr, thresholds = roc_curve(y_test.values, rf_opt_pred_prob[:, 1])
    roc_auc = auc(fpr, tpr)
        
    # Save FPR, TPR, thresholds        
    MonteCarloRuns_dict['FPR_MC', MonteCarlo_i] = fpr        
    MonteCarloRuns_dict['TPR_MC', MonteCarlo_i] = tpr
    MonteCarloRuns_dict['Thresholds_MC', MonteCarlo_i] = thresholds
    
    #-------------- Save RFopt_params_SMOTE and rf_opt_SMOTE -----------------------------
    MonteCarloRuns_dict['RandomForestOptimum_params_SMOTE', MonteCarlo_i] = RFopt_params_SMOTE
    MonteCarloRuns_dict['RF_opt_model_SMOTE', MonteCarlo_i] = rf_opt_SMOTE
    MonteCarloRuns_dict['RF_opt_PredictedProbabilities_SMOTE', MonteCarlo_i] = rf_opt_pred_prob_SMOTE
    MonteCarloRuns_dict['RF_fitted_opt_SMOTE', MonteCarlo_i] = RF_fitted_opt_SMOTE
    
    fpr_SMOTE, tpr_SMOTE, thresholds_SMOTE = roc_curve(y_test.values, rf_opt_pred_prob_SMOTE[:, 1])
    roc_auc_SMOTE = auc(fpr_SMOTE, tpr_SMOTE)
        
    # Save FPR_SMOTE, TPR_SMOTE, thresholds_SMOTE
    MonteCarloRuns_dict['FPR_MC_smote', MonteCarlo_i] = fpr_SMOTE
    MonteCarloRuns_dict['TPR_MC_smote', MonteCarlo_i] = tpr_SMOTE
    MonteCarloRuns_dict['Thresholds_MC_smote', MonteCarlo_i] = thresholds_SMOTE
    
    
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
    
    Test_CM = confusion_matrix(y_test.values, pred_vals)
    MonteCarloRuns_dict['TEST_Conf_matrix', MonteCarlo_i] = Test_CM
    
    plt.plot(fpr_SMOTE, tpr_SMOTE, lw=lw, color='r', linestyle='-', label='ROC: SMOTE (area = %0.2f)' % (roc_auc_SMOTE))
    pred_vals_SMOTE = np.zeros(rf_opt_pred_prob_SMOTE.shape[0])
    for r in range(rf_opt_pred_prob_SMOTE.shape[0]):
        if rf_opt_pred_prob_SMOTE[r,0] > rf_opt_pred_prob_SMOTE[r,1]:
            pred_vals_SMOTE[r] = 0
        elif rf_opt_pred_prob_SMOTE[r,0] < rf_opt_pred_prob_SMOTE[r,1]:
            pred_vals_SMOTE[r] = 1
    
    Test_CM_SMOTE = confusion_matrix(y_test.values, pred_vals_SMOTE)
    MonteCarloRuns_dict['TEST_Conf_matrix_SMOTE', MonteCarlo_i] = Test_CM_SMOTE
    
    plt.plot([0, 1], [0, 1], linestyle='--', lw=lw, color='k',
             label='Random Guessing')
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC curves')
    plt.legend(loc="lower right")
    plt.show()
    
    
    #-------------- Plot Precision-Recall curves ------------------------------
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
    plt.legend()
    plt.title('Precision-Recall curves')
    plt.legend(loc='best')
    plt.show()
    
k = 111  # for MonteCarlo_i in range(0, MC_runs)


# pickle data for further visualization purposes
#import pickle
outfile = open(filename_for_saving_reasons,'wb')
pickle.dump([CV_folds, MC_runs, TrainTest_SplitRatio, DropPerc_MissingVals, MonteCarloRuns_dict], outfile)
outfile.close()

# # Un-pickle saved data...
# import pickle
# # filename_for_saving_reasons = ''
# infile = open(filename_for_saving_reasons,'rb')
# new_dict = pickle.load(infile)
# infile.close()









