close all;
clear all;
clc;

%% === RY skew ====
load RY_NN_Results.mat
SubTypes = Results.Subtypes;
RY_acc = Results.Accuracy;
RY_F1 = Results.MacroF1;
RY_MCC = Results.MCC;
RY_recall = Results.BalancedAccuracy;
RY_precision = mean(Results.Precision);
RY_AUC = mean(Results.AUC);

RY_metrics = [RY_acc, RY_F1, RY_MCC, RY_recall, RY_precision, RY_AUC];

RY_norm_Cmat = Results.NormalizedConfusionMatrix;

figure;
imagesc(RY_norm_Cmat);

colorbar;
clim([0 1]);

xticks(1:21);
yticks(1:21);

xticklabels(SubTypes);
yticklabels(SubTypes);


xlabel('Predicted Class');
ylabel('True Class');
%% === GC skew ====
load GC_CNN_Results.mat
GC_acc = Results.Accuracy;
GC_F1 = Results.MacroF1;
GC_MCC = Results.MCC;
GC_recall = Results.BalancedAccuracy;
GC_precision = mean(Results.Precision);
GC_AUC = mean(Results.AUC);

GC_metrics = [GC_acc, GC_F1, GC_MCC, GC_recall, GC_precision, GC_AUC];


GC_norm_Cmat = Results.NormalizedConfusionMatrix;

figure;
imagesc(GC_norm_Cmat);

colorbar;
clim([0 1]);

xticks(1:21);
yticks(1:21);

xticklabels(SubTypes);
yticklabels(SubTypes);


xlabel('Predicted Class');
ylabel('True Class');
%% ===== AT ======
load AT_CNN_Results.mat
AT_acc = Results.Accuracy;
AT_F1 = Results.MacroF1;
AT_MCC = Results.MCC;
AT_recall = Results.BalancedAccuracy;
AT_precision = mean(Results.Precision);
AT_AUC = mean(Results.AUC);

AT_metrics = [AT_acc, AT_F1, AT_MCC, AT_recall, AT_precision, AT_AUC];


AT_norm_Cmat = Results.NormalizedConfusionMatrix;

figure;
imagesc(AT_norm_Cmat);

colorbar;
clim([0 1]);

xticks(1:21);
yticks(1:21);

xticklabels(SubTypes);
yticklabels(SubTypes);


xlabel('Predicted Class');
ylabel('True Class');

%% ==== Bar plot
data = [RY_metrics', GC_metrics', AT_metrics'];
figure
bar(data)

metric_var = ["Accuracy", "F1 score", "Recall", "Precision", "MCC", "AUC"];
xticklabels(metric_var);
xtickangle(45)
ylabel('Score')
% figure
% 
% 
% bar(RY_metrics)
% hold on;
% bar(GC_metrics)
% hold on;
% bar(AT_metrics)
