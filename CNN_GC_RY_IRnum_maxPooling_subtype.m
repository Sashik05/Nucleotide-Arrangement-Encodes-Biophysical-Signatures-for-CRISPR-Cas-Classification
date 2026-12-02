%% =========================================================
%  CNN - 2 CHANNEL INPUT (GC SKEW + RY SKEW) 
%% =========================================================

clear; 
tic

%% ================== LOAD DATA ==================
load('SubType_features.mat')
load('Subtype_seq_GCskew.mat')

uniqueTypes = [
    "I-A","I-B","I-C","I-D","I-E","I-F","I-G","I-U", ...
    "II-A","II-B","II-C", ...
    "III-A","III-B","III-C","III-D", ...
    "IV-A", ...
    "V-A","V-F","V-K",...
    "VI-A","VI-B"
    ];

%% ================== BUILD DATA (2-CHANNEL) ==================
X = {};
y = [];

for t = 1:numel(uniqueTypes)

    parts = split(uniqueTypes(t), "-");
    base = char("SubType_" + parts(1) + "_" + parts(2) + "_");

    seqID  = eval([base 'seqID']);
    seqLen = eval([base 'seqLen']);
    GCskew = eval([base 'GCskew']);
    ATskew = eval([base 'ATskew']);
    PY     = eval([base 'PY_frac']);
    IRseq  = eval([base 'IRseq']);

    valid = ~isnan(PY);

    seqID  = seqID(valid,:);
    seqLen = seqLen(valid);
    GCskew = GCskew(valid);
    ATskew = ATskew(valid);
    IRseq = IRseq(valid);
    for i = 1:numel(GCskew)

        L = seqLen(i);
        if L < 2, continue; end

        %% ===== FULL SKEW =====
        skew_full = seqID(i,1:L);
        if std(skew_full) > 0
            skew_full = (skew_full - mean(skew_full)) / std(skew_full);
        else
            skew_full = zeros(size(skew_full));
        end

        %% ===== GC SKEW =====
        skew_gc = GCskew{i};
        if isempty(skew_gc) || numel(skew_gc) ~= L
            continue;
        end

        if std(skew_gc) > 1e-8
            skew_gc = (skew_gc - mean(skew_gc)) / std(skew_gc);
        else
            skew_gc = zeros(size(skew_gc));
        end
        %% ====== AT SKEW ====== 
        % skew_at = ATskew{i};
        % if isempty(skew_at) || numel(skew_at) ~= L
        %     continue;
        % end
        % 
        % if std(skew_at) > 1e-8
        %     skew_at = (skew_at - mean(skew_at)) / std(skew_at);
        % else
        %     skew_at = zeros(size(skew_at));
        % end

        % %% ===== IR SEQUENCE =====
        % ir_raw = IRseq{i};
        % 
        % if isempty(ir_raw)
        %     continue;
        % end
        % 
        % % Convert cell -> char if needed
        % if iscell(ir_raw)
        %     ir_raw = ir_raw{1};
        % end
        % 
        % ir_raw = upper(char(ir_raw));
        % 
        % %% ===== NUMERICAL ENCODING + ZERO PADDING =====
        % ir_num = zeros(1, L);
        % 
        % for k = 1:length(ir_raw)
        % 
        %     switch ir_raw(k)
        % 
        %         case 'A'
        %             ir_num(k) = 1;
        % 
        %         case 'C'
        %             ir_num(k) = 2;
        % 
        %         case 'G'
        %             ir_num(k) = 3;
        % 
        %         case 'T'
        %             ir_num(k) = 4;
        % 
        %         otherwise
        %             ir_num(k) = 0;
        %     end
        % end

        %% ===== POSITION =====
        pos = linspace(0,1,L);

        %% ===== FINAL INPUT =====
        % X{end+1,1} = [pos; skew_gc; skew_full; ir_num];
        % X{end+1,1} = [skew_gc; skew_full];
        % X{end+1,1} = [skew_at; skew_full];
        X{end+1,1} = [skew_full; skew_gc];
        y(end+1,1) = t-1;
    end
end

%% ================== SHUFFLE ==================
rng(1)
idx = randperm(numel(X));
X = X(idx);
y = y(idx);

%% ================== STRATIFIED SPLIT ==================

rng(1)

y_all = y(:);
X_all = X;

% Convert to categorical for stratification
Y_all = categorical(y_all);

% --- First split: Train+Val vs Test (90% / 10%) ---
% cv1 = cvpartition(Y_all, 'HoldOut', 0.10);
cv1 = cvpartition(Y_all, 'HoldOut', 0.10, 'Stratify', true);

idx_trainval = training(cv1);
idx_test     = test(cv1);

X_trainval = X_all(idx_trainval);
Y_trainval = Y_all(idx_trainval);

X_test = X_all(idx_test);
Y_test = Y_all(idx_test);

% --- Second split: Train vs Validation (85% / 15% of remaining) ---
% cv2 = cvpartition(Y_trainval, 'HoldOut', 0.15);
cv2 = cvpartition(Y_trainval, 'HoldOut', 0.15, 'Stratify', true);


idx_train = training(cv2);
idx_val   = test(cv2);

X_train = X_trainval(idx_train);
Y_train = Y_trainval(idx_train);

X_val = X_trainval(idx_val);
Y_val = Y_trainval(idx_val);

% Numeric labels (if needed later)
y_train = double(Y_train) - 1;
y_test  = double(Y_test) - 1;

classes = unique(y_train);
nClasses = numel(classes);

%% ================== MIN LENGTH ==================
minLen = min(cellfun(@(x) size(x,2), X_train));
%% ================== CLASS WEIGHTS ==================
alpha = 0.53621;

classWeights = zeros(numel(classes),1);
for i = 1:numel(classes)
    c = classes(i);
    classWeights(i) = numel(y_train) / (sum(y_train == c).^alpha);
end
classWeights = classWeights / mean(classWeights);

% 
% beta = 0.99832;  % tune between 0.99–0.9999
% 
% classWeights = zeros(numel(classes),1);
% 
% for i = 1:numel(classes)
%     n_i = sum(y_train == classes(i));
%     classWeights(i) = (1 - beta) / (1 - beta^n_i);
% end
% 
% classWeights = classWeights / mean(classWeights);

%% ================== CNN ==================
layers = [

    sequenceInputLayer(2, 'MinLength', minLen)   

    convolution1dLayer(5, 57, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer

    convolution1dLayer(13, 124, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer

    convolution1dLayer(15, 214, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer

    globalMaxPooling1dLayer

    dropoutLayer(0.38718)

    fullyConnectedLayer(nClasses)
    softmaxLayer

    classificationLayer( ...
        'Classes', categorical(classes), ...
        'ClassWeights', classWeights)
];

%% ================== TRAIN ==================
options = trainingOptions('adam', ...
    'MaxEpochs',100, ...
    'MiniBatchSize',64, ...
    'InitialLearnRate',0.0005813, ...
    'L2Regularization',2.9084e-05, ...
    'Shuffle','every-epoch', ...
    'ValidationData',{X_val,Y_val}, ...
    'ValidationFrequency',50, ...
    'ValidationPatience',30, ...
    'ExecutionEnvironment','cpu', ...
    'Verbose',false, ...
    'Plots','training-progress');

net = trainNetwork(X_train, Y_train, layers, options);

%% ================== EVALUATION ==================
YPred = classify(net, X_test);
score = predict(net, X_test);

y_pred = double(YPred) - 1;
accuracy = mean(y_pred == y_test);

fprintf('\nAccuracy (FUSED 3-CHANNEL): %.2f%%\n', accuracy*100);

%% ================== CONFUSION MATRIX ==================
C = confusionmat(y_test, y_pred);

disp(array2table(C, ...
    'VariableNames', strcat('Pred_',uniqueTypes), ...
    'RowNames', strcat('True_',uniqueTypes)))

%% ================== METRICS ==================
TP = diag(C);
FP = sum(C,1)' - TP;
FN = sum(C,2) - TP;

precision = TP ./ (TP + FP);
recall    = TP ./ (TP + FN);

precision(isnan(precision)) = 0;
recall(isnan(recall)) = 0;

F1 = 2 * (precision .* recall) ./ (precision + recall);
F1(isnan(F1)) = 0;

macroF1 = mean(F1);
weightedF1 = sum(F1 .* sum(C,2)) / sum(C(:));
balanced_accuracy = mean(recall);

%% ================== MCC ==================
t_k = sum(C,1)';
p_k = sum(C,2);
c = sum(diag(C));
s = sum(C(:));

den = sqrt((s^2 - sum(t_k.^2)) * (s^2 - sum(p_k.^2)));

if den <= 1e-12
    MCC = 0;
else 
    MCC = (c*s - sum(t_k .* p_k)) / den;
end

%% ================== BRIER SCORE ==================
nClasses = size(score,2);

Y_onehot = zeros(numel(y_test), nClasses);

for i = 1:numel(y_test)
    Y_onehot(i, y_test(i)+1) = 1;
end

brierScore = mean(sum((score - Y_onehot).^2,2));

%% ================== ROC + AUC ==================
AUC = zeros(nClasses,1);

for k = 1:nClasses
    [~,~,~,AUC(k)] = perfcurve(y_test, score(:,k), k-1);
end
%% ================== DISPLAY ==================
fprintf('\n===== PERFORMANCE (FUSED) =====\n');
fprintf('Accuracy          : %.2f %%\n', accuracy*100);
fprintf('Balanced Accuracy : %.2f %%\n', balanced_accuracy*100);
fprintf('Macro-F1          : %.3f\n', macroF1);
fprintf('Weighted-F1       : %.3f\n', weightedF1);
fprintf('MCC               : %.4f\n', MCC);
fprintf('Brier Score       : %.4f\n', brierScore);


figure; hold on
colors = lines(nClasses);

for k = 1:nClasses
    [fpr,tpr] = perfcurve(y_test, score(:,k), k-1);
    plot(fpr,tpr,'LineWidth',2,'Color',colors(k,:))
end

legend(uniqueTypes)
xlabel('FPR'); ylabel('TPR');
title('ROC (One-vs-Rest)')
grid on

%% ================== Normalized Confusion Matrix ==================
C_norm = C ./ sum(C,2);

figure
imagesc(C_norm); colorbar; clim([0 1])

xticks(1:nClasses)
yticks(1:nClasses)
xticklabels(uniqueTypes)
yticklabels(uniqueTypes)

title('Normalized Confusion Matrix')

for i = 1:nClasses
    for j = 1:nClasses
        text(j,i,sprintf('%.2f',C_norm(i,j)), ...
            'HorizontalAlignment','center','Color','w');
    end
end

figure
bar(AUC)
xlabel('SubTypes'); ylabel('AUC');
figure
bar(F1)
xlabel('SubTypes'); ylabel('F1 score');
%%% ===== Without the numbers ===== %%%%
C_norm = C ./ sum(C,2);

figure
imagesc(C_norm);
colorbar;
clim([0 1]);

xticks(1:nClasses);
yticks(1:nClasses);
xticklabels(uniqueTypes);
yticklabels(uniqueTypes);

xlabel('Predicted Class');
ylabel('True Class');
title('Normalized Confusion Matrix');

%% ================== PER-CLASS MCC ==================
MCC_perClass = zeros(nClasses,1);

for k = 1:nClasses

    TP = C(k,k);

    FP = sum(C(:,k)) - TP;

    FN = sum(C(k,:)) - TP;

    TN = sum(C(:)) - TP - FP - FN;

    denom = sqrt((TP+FP)*(TP+FN)*(TN+FP)*(TN+FN));

    if denom < eps
        MCC_perClass(k) = 0;
    else
        MCC_perClass(k) = (TP*TN - FP*FN) / denom;
    end

end


%% ================== SAVE ALL METRICS ==================

Results = struct();

% Overall performance
Results.Accuracy           = accuracy;
Results.BalancedAccuracy   = balanced_accuracy;
Results.MacroF1            = macroF1;
Results.WeightedF1         = weightedF1;
Results.MCC                = MCC;
Results.BrierScore         = brierScore;

% Per-class metrics
Results.Subtypes           = uniqueTypes;
Results.Precision          = precision;
Results.Recall             = recall;
Results.F1                 = F1;
Results.MCC_perClass       = MCC_perClass;
Results.AUC                = AUC;

% Confusion matrices
Results.ConfusionMatrix           = C;
Results.NormalizedConfusionMatrix = C_norm;

% Predictions
Results.TrueLabels        = y_test;
Results.PredictedLabels   = y_pred;
Results.PredictedScores   = score;

% Save to MAT file
save('RY_GC_CNN_Results.mat','Results');

fprintf('\nResults saved to CNN_Results.mat\n');
