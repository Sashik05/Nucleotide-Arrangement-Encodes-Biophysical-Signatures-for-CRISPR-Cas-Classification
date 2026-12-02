close all; 
clear all; clc;
%% === RY skew ====
load RY_GC_CNN_Results.mat
SubTypes = Results.Subtypes;
acc = Results.Accuracy;
F1 = Results.MacroF1;
MCC = Results.MCC;
recall = Results.BalancedAccuracy;
precision = mean(Results.Precision);
AUC = mean(Results.AUC);

metrics = [acc, F1, MCC, recall, precision, AUC];

norm_Cmat = Results.NormalizedConfusionMatrix;

figure;
imagesc(norm_Cmat);

colorbar;
clim([0 1]);

xticks(1:21);
yticks(1:21);

xticklabels(SubTypes);
yticklabels(SubTypes);

% title('Normalized Confusion Matrix')

for i = 1:21
    for j = 1:21
        if norm_Cmat(i,j) >= 0.2
            text(j, i, sprintf('%.2f', norm_Cmat(i,j)), ...
                'HorizontalAlignment', 'center', ...
                'Color', 'b', ...
                'FontSize', 8);sub
        end
    end
end

xlabel('Predicted Class');
ylabel('True Class');