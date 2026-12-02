%% =========================================================
% ROBUST CNN - 2 CHANNEL INPUT

%% =========================================================

clear;
clc;
close all;

tic
%% =========================================================
% LOAD DATA
%% =========================================================

load('SubType_features.mat');
load('Subtype_seq_GCskew.mat');
%% =========================================================
% SETTINGS
%% =========================================================

nRuns = 50;

% Base random seed
baseSeed = 100;

% Train/Validation/Test proportions
testFraction = 0.10;
validationFraction = 0.15;

% Number of classes
uniqueTypes = [
    "I-A","I-B","I-C","I-D","I-E","I-F","I-G","I-U", ...
    "II-A","II-B","II-C", ...
    "III-A","III-B","III-C","III-D", ...
    "IV-A", ...
    "V-A","V-F","V-K",...
    "VI-A","VI-B"
    ];

nClasses = numel(uniqueTypes);

fprintf('\n=========================================================\n');
fprintf(' ROBUST 2-CHANNEL CNN\n');
fprintf(' Number of classes : %d\n', nClasses);
fprintf(' Number of runs    : %d\n', nRuns);
fprintf('=========================================================\n');





%% =========================================================
% BUILD DATA
%
% Channel 1 = Full Skew
% Channel 2 = GC Skew
%% =========================================================

X = {};
y = [];

fprintf('\nBuilding dataset...\n');

for t = 1:numel(uniqueTypes)

    parts = split(uniqueTypes(t), "-");

    base = char( ...
        "SubType_" + parts(1) + "_" + parts(2) + "_");

    seqID  = eval([base 'seqID']);
    seqLen = eval([base 'seqLen']);
    GCskew = eval([base 'GCskew']);
    ATskew = eval([base 'ATskew']);
    PY     = eval([base 'PY_frac']);
    IRseq  = eval([base 'IRseq']);

    % Remove invalid PY samples
    valid = ~isnan(PY);

    seqID  = seqID(valid,:);
    seqLen = seqLen(valid);
    GCskew = GCskew(valid);
    ATskew = ATskew(valid);
    IRseq  = IRseq(valid);

    for i = 1:numel(GCskew)

        L = seqLen(i);

        % Minimum sequence length
        if L < 2
            continue;
        end

        %% =================================================
        % FULL SKEW
        %% =================================================

        skew_full = seqID(i,1:L);

        if std(skew_full) > 1e-8

            skew_full = ...
                (skew_full - mean(skew_full)) / std(skew_full);

        else

            skew_full = zeros(size(skew_full));

        end


        %% =================================================
        % GC SKEW
        %% =================================================

        skew_gc = GCskew{i};

        if isempty(skew_gc) || numel(skew_gc) ~= L
            continue;
        end

        skew_gc = skew_gc(:)';

        if std(skew_gc) > 1e-8

            skew_gc = ...
                (skew_gc - mean(skew_gc)) / std(skew_gc);

        else

            skew_gc = zeros(size(skew_gc));

        end


        %% =================================================
        % FINAL 2-CHANNEL INPUT
        %% =================================================

        X{end+1,1} = [skew_full; skew_gc];

        % MATLAB class index starts from 0 here
        y(end+1,1) = t - 1;

    end

end


fprintf('Total samples: %d\n', numel(X));

%% =========================================================
% CHECK CLASS DISTRIBUTION
%% =========================================================

nClasses = 21;

% Make sure subtype names are a column vector
uniqueTypes = uniqueTypes(:);

% Preallocate class counts
classCounts = zeros(nClasses,1);

% Count samples belonging to each class
for k = 1:nClasses
    classCounts(k) = sum(y == (k-1));
end

% Check dimensions
fprintf('\nNumber of subtype labels : %d\n', numel(uniqueTypes));
fprintf('Number of class counts   : %d\n', numel(classCounts));
fprintf('Number of samples        : %d\n', numel(y));

% Create table
ClassDistribution = table( ...
    uniqueTypes, ...
    classCounts, ...
    'VariableNames', ...
    {'Subtype','NumberOfSamples'});

disp(ClassDistribution);

%% =========================================================
% SHUFFLE DATA ONCE
%% =========================================================

rng(baseSeed,'twister');

idx = randperm(numel(X));

X = X(idx);
y = y(idx);


%% =========================================================
% PREALLOCATE OVERALL METRICS
%% =========================================================

Accuracy_all       = zeros(nRuns,1);
BalancedAcc_all    = zeros(nRuns,1);
MacroF1_all        = zeros(nRuns,1);
WeightedF1_all     = zeros(nRuns,1);
MCC_overall_all    = zeros(nRuns,1);
Brier_all          = zeros(nRuns,1);


%% =========================================================
% PREALLOCATE PER-CLASS METRICS
%% =========================================================

Precision_all = NaN(nRuns,nClasses);
Recall_all    = NaN(nRuns,nClasses);
F1_all        = NaN(nRuns,nClasses);
MCC_all       = NaN(nRuns,nClasses);
AUC_all       = NaN(nRuns,nClasses);
Support_all   = zeros(nRuns,nClasses);


%% =========================================================
% SAVE CONFUSION MATRICES
%% =========================================================

ConfusionMatrices = zeros(nClasses,nClasses,nRuns);


%% =========================================================
% REPEATED TRAINING
%% =========================================================

for run = 1:nRuns

    fprintf('\n\n=========================================================\n');
    fprintf(' RUN %d / %d\n',run,nRuns);
    fprintf('=========================================================\n');

    %% =====================================================
    % RANDOM SEED
    %% =====================================================

    rng(baseSeed + run - 1,'twister');


    %% =====================================================
    % CATEGORICAL LABELS
    %% =====================================================

    Y_all = categorical(y);


    %% =====================================================
    % FIRST SPLIT
    %
    % 90%% Train + Validation
    % 10%% Test
    %% =====================================================

    cv1 = cvpartition( ...
        Y_all, ...
        'HoldOut',testFraction, ...
        'Stratify',true);

    idx_trainval = training(cv1);
    idx_test     = test(cv1);

    X_trainval = X(idx_trainval);
    Y_trainval = Y_all(idx_trainval);

    X_test = X(idx_test);
    Y_test = Y_all(idx_test);


    %% =====================================================
    % SECOND SPLIT
    %
    % 85%% Training
    % 15%% Validation
    %
    % Therefore approximately:
    %
    % Training   = 76.5%%
    % Validation = 13.5%%
    % Test       = 10%%
    %% =====================================================

    cv2 = cvpartition( ...
        Y_trainval, ...
        'HoldOut',validationFraction, ...
        'Stratify',true);

    idx_train = training(cv2);
    idx_val   = test(cv2);

    X_train = X_trainval(idx_train);
    Y_train = Y_trainval(idx_train);

    X_val = X_trainval(idx_val);
    Y_val = Y_trainval(idx_val);


    %% =====================================================
    % NUMERIC LABELS
    %% =====================================================

    y_train = double(Y_train) - 1;
    y_test  = double(Y_test) - 1;


    %% =====================================================
    % CLASS COUNTS
    %% =====================================================

    trainCounts = zeros(nClasses,1);

    for k = 1:nClasses

        trainCounts(k) = ...
            sum(y_train == k-1);

    end


    %% =====================================================
    % CHECK FOR MISSING TRAINING CLASSES
    %% =====================================================

    if any(trainCounts == 0)

        warning( ...
            'Run %d contains a class with zero training samples.', ...
            run);

    end


    %% =====================================================
    % CLASS WEIGHTS
    %% =====================================================

    alpha = 0.80224;

    classWeights = zeros(nClasses,1);

    for k = 1:nClasses

        if trainCounts(k) > 0

            classWeights(k) = ...
                numel(y_train) / ...
                (trainCounts(k)^alpha);

        else

            classWeights(k) = 0;

        end

    end

    % Normalize weights
    nonzeroWeights = classWeights > 0;

    if any(nonzeroWeights)

        classWeights(nonzeroWeights) = ...
            classWeights(nonzeroWeights) ./ ...
            mean(classWeights(nonzeroWeights));

    end


    %% =====================================================
    % DISPLAY CLASS WEIGHTS FOR FIRST RUN
    %% =====================================================

    if run == 1

        WeightTable = table( ...
            uniqueTypes(:), ...
            trainCounts, ...
            classWeights, ...
            'VariableNames', ...
            {'Subtype','TrainingCount','ClassWeight'});

        fprintf('\n===== CLASS WEIGHTS =====\n');
        disp(WeightTable);

    end


    %% =====================================================
    % CNN ARCHITECTURE
    %% =====================================================

    layers = [

    sequenceInputLayer(2, 'MinLength', minLen)   

    convolution1dLayer(5, 35, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer

    convolution1dLayer(15, 122, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer

    convolution1dLayer(15, 214, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer

    globalMaxPooling1dLayer

    dropoutLayer(0.22267)

    fullyConnectedLayer(nClasses)
    softmaxLayer

    classificationLayer( ...
        'Classes', categorical(classes), ...
        'ClassWeights', classWeights)
];


    %% =====================================================
    % TRAINING OPTIONS
    %% =====================================================

   options = trainingOptions('adam', ...
    'MaxEpochs',100, ...
    'MiniBatchSize',64, ...
    'InitialLearnRate',0.00035702, ...
    'L2Regularization',3.7944e-07, ...
    'Shuffle','every-epoch', ...
    'ValidationData',{X_val,Y_val}, ...
    'ValidationFrequency',50, ...
    'ValidationPatience',30, ...
    'ExecutionEnvironment','cpu', ...
    'Verbose',false, ...
    'Plots','none');

    %% =====================================================
    % TRAIN
    %% =====================================================

    fprintf('Training CNN...\n');

    net = trainNetwork( ...
        X_train, ...
        Y_train, ...
        layers, ...
        options);


    %% =====================================================
    % TEST PREDICTION
    %% =====================================================

    fprintf('Testing CNN...\n');

    YPred = classify(net,X_test);

    score = predict(net,X_test);

    y_pred = double(YPred) - 1;


    %% =====================================================
    % CONFUSION MATRIX
    %
    % Explicit order ensures all 21 classes are retained.
    %% =====================================================

    C = confusionmat( ...
        y_test, ...
        y_pred, ...
        'Order',0:nClasses-1);

    ConfusionMatrices(:,:,run) = C;


    %% =====================================================
    % OVERALL ACCURACY
    %% =====================================================

    accuracy = mean(y_pred == y_test);

    Accuracy_all(run) = accuracy;


    %% =====================================================
    % PER-CLASS TP / FP / FN
    %% =====================================================

    TP = diag(C);

    FP = sum(C,1)' - TP;

    FN = sum(C,2) - TP;

    TN = sum(C(:)) - TP - FP - FN;


    %% =====================================================
    % SUPPORT
    %% =====================================================

    Support = sum(C,2);

    Support_all(run,:) = Support';


    %% =====================================================
    % PRECISION
    %% =====================================================

    precision = zeros(nClasses,1);

    for k = 1:nClasses

        denominator = TP(k) + FP(k);

        if denominator > 0

            precision(k) = ...
                TP(k) / denominator;

        else

            precision(k) = NaN;

        end

    end

    Precision_all(run,:) = precision';


    %% =====================================================
    % RECALL
    %% =====================================================

    recall = zeros(nClasses,1);

    for k = 1:nClasses

        denominator = TP(k) + FN(k);

        if denominator > 0

            recall(k) = ...
                TP(k) / denominator;

        else

            recall(k) = NaN;

        end

    end

    Recall_all(run,:) = recall';


    %% =====================================================
    % F1
    %% =====================================================

    F1 = zeros(nClasses,1);

    for k = 1:nClasses

        denominator = ...
            precision(k) + recall(k);

        if denominator > 0 && ...
                ~isnan(denominator)

            F1(k) = ...
                2 * precision(k) * recall(k) / ...
                denominator;

        else

            F1(k) = NaN;

        end

    end

    F1_all(run,:) = F1';


    %% =====================================================
    % PER-CLASS MCC
    %% =====================================================

    MCC_perClass = zeros(nClasses,1);

    for k = 1:nClasses

        TP_k = TP(k);
        FP_k = FP(k);
        FN_k = FN(k);
        TN_k = TN(k);

        denominator = sqrt( ...
            (TP_k + FP_k) * ...
            (TP_k + FN_k) * ...
            (TN_k + FP_k) * ...
            (TN_k + FN_k));

        if denominator > eps

            MCC_perClass(k) = ...
                (TP_k*TN_k - FP_k*FN_k) / ...
                denominator;

        else

            MCC_perClass(k) = NaN;

        end

    end

    MCC_all(run,:) = MCC_perClass';


    %% =====================================================
    % BALANCED ACCURACY
    %% =====================================================

    recall_valid = recall(~isnan(recall));

    if isempty(recall_valid)

        balanced_accuracy = NaN;

    else

        balanced_accuracy = ...
            mean(recall_valid);

    end

    BalancedAcc_all(run) = balanced_accuracy;


    %% =====================================================
    % MACRO F1
    %% =====================================================

    F1_valid = F1(~isnan(F1));

    if isempty(F1_valid)

        macroF1 = NaN;

    else

        macroF1 = mean(F1_valid);

    end

    MacroF1_all(run) = macroF1;


    %% =====================================================
    % WEIGHTED F1
    %% =====================================================

    validF1 = ~isnan(F1);

    if any(validF1)

        weightedF1 = ...
            sum(F1(validF1) .* Support(validF1)) / ...
            sum(Support(validF1));

    else

        weightedF1 = NaN;

    end

    WeightedF1_all(run) = weightedF1;


    %% =====================================================
    % OVERALL MULTI-CLASS MCC
    %% =====================================================

    t_k = sum(C,1)';

    p_k = sum(C,2);

    c = sum(diag(C));

    s = sum(C(:));

    denominator = sqrt( ...
        (s^2 - sum(t_k.^2)) * ...
        (s^2 - sum(p_k.^2)));

    if denominator > eps

        MCC_overall = ...
            (c*s - sum(t_k .* p_k)) / ...
            denominator;

    else

        MCC_overall = 0;

    end

    MCC_overall_all(run) = MCC_overall;


    %% =====================================================
    % BRIER SCORE
    %% =====================================================

    Y_onehot = zeros(numel(y_test),nClasses);

    for i = 1:numel(y_test)

        classIndex = y_test(i) + 1;

        if classIndex >= 1 && ...
                classIndex <= nClasses

            Y_onehot(i,classIndex) = 1;

        end

    end

    brierScore = ...
        mean(sum((score - Y_onehot).^2,2));

    Brier_all(run) = brierScore;


    %% =====================================================
    % PER-CLASS AUC
    %% =====================================================

    AUC = NaN(nClasses,1);

    for k = 1:nClasses

        positiveClass = (y_test == k-1);

        negativeClass = (y_test ~= k-1);

        % AUC is only defined if both classes exist
        if any(positiveClass) && any(negativeClass)

            try

                [~,~,~,aucValue] = perfcurve( ...
                    y_test, ...
                    score(:,k), ...
                    k-1);

                AUC(k) = aucValue;

            catch

                AUC(k) = NaN;

            end

        end

    end

    AUC_all(run,:) = AUC';


    %% =====================================================
    % PRINT RUN RESULTS
    %% =====================================================

    fprintf('\nRun %d results:\n',run);

    fprintf('Accuracy          : %.2f %%\n', ...
        accuracy*100);

    fprintf('Balanced Accuracy : %.2f %%\n', ...
        balanced_accuracy*100);

    fprintf('Macro-F1          : %.4f\n', ...
        macroF1);

    fprintf('Weighted-F1       : %.4f\n', ...
        weightedF1);

    fprintf('MCC               : %.4f\n', ...
        MCC_overall);

    fprintf('Brier Score       : %.4f\n', ...
        brierScore);


    %% =====================================================
    % PRINT PER-CLASS PERFORMANCE FOR THIS RUN
    %% =====================================================

    RunTable = table( ...
        uniqueTypes(:), ...
        Support, ...
        precision, ...
        recall, ...
        F1, ...
        MCC_perClass, ...
        AUC, ...
        'VariableNames', ...
        {'Subtype','Support','Precision', ...
         'Recall','F1','MCC','AUC'});

    fprintf('\n===== PER-CLASS PERFORMANCE - RUN %d =====\n',run);

    disp(RunTable);

end


%% =========================================================
% FINAL ROBUST SUMMARY
%% =========================================================

fprintf('\n\n=========================================================\n');
fprintf(' ROBUST PERFORMANCE SUMMARY\n');
fprintf(' %d INDEPENDENT STRATIFIED RUNS\n',nRuns);
fprintf('=========================================================\n');


%% =========================================================
% OVERALL MEAN AND SD
%% =========================================================

fprintf('\n===== OVERALL PERFORMANCE =====\n');

fprintf('Accuracy          : %.2f +/- %.2f %%\n', ...
    mean(Accuracy_all,'omitnan')*100, ...
    std(Accuracy_all,0,'omitnan')*100);

fprintf('Balanced Accuracy : %.2f +/- %.2f %%\n', ...
    mean(BalancedAcc_all,'omitnan')*100, ...
    std(BalancedAcc_all,0,'omitnan')*100);

fprintf('Macro-F1          : %.4f +/- %.4f\n', ...
    mean(MacroF1_all,'omitnan'), ...
    std(MacroF1_all,0,'omitnan'));

fprintf('Weighted-F1       : %.4f +/- %.4f\n', ...
    mean(WeightedF1_all,'omitnan'), ...
    std(WeightedF1_all,0,'omitnan'));

fprintf('MCC               : %.4f +/- %.4f\n', ...
    mean(MCC_overall_all,'omitnan'), ...
    std(MCC_overall_all,0,'omitnan'));

fprintf('Brier Score       : %.4f +/- %.4f\n', ...
    mean(Brier_all,'omitnan'), ...
    std(Brier_all,0,'omitnan'));


%% =========================================================
% PER-CLASS MEAN AND SD
%% =========================================================

Precision_mean =  mean(Precision_all,1,'omitnan');

Precision_SD = std(Precision_all,0,1,'omitnan');


Recall_mean =  mean(Recall_all,1,'omitnan');

Recall_SD = std(Recall_all,0,1,'omitnan');


F1_mean = mean(F1_all,1,'omitnan');

F1_SD = std(F1_all,0,1,'omitnan');


MCC_mean = mean(MCC_all,1,'omitnan');

MCC_SD = std(MCC_all,0,1,'omitnan');


AUC_mean = mean(AUC_all,1,'omitnan');

AUC_SD = std(AUC_all,0,1,'omitnan');


Support_mean = mean(Support_all,1);


%% =========================================================
% FINAL PER-CLASS TABLE
%% =========================================================

PerClassResults = table( ...
    uniqueTypes(:), ...
    Support_mean', ...
    Precision_mean', ...
    Precision_SD', ...
    Recall_mean', ...
    Recall_SD', ...
    F1_mean', ...
    F1_SD', ...
    MCC_mean', ...
    MCC_SD', ...
    AUC_mean', ...
    AUC_SD', ...
    'VariableNames', { ...
    'Subtype', ...
    'MeanSupport', ...
    'Precision_Mean', ...
    'Precision_SD', ...
    'Recall_Mean', ...
    'Recall_SD', ...
    'F1_Mean', ...
    'F1_SD', ...
    'MCC_Mean', ...
    'MCC_SD', ...
    'AUC_Mean', ...
    'AUC_SD'});


%% =========================================================
% DISPLAY FINAL PER-CLASS TABLE
%% =========================================================

fprintf('\n=========================================================\n');
fprintf(' FINAL PER-CLASS PERFORMANCE\n');
fprintf('=========================================================\n');

disp(PerClassResults);


%% =========================================================
% CREATE READABLE MEAN +/- SD TABLE
%% =========================================================

Precision_Text = strings(nClasses,1);
Recall_Text    = strings(nClasses,1);
F1_Text        = strings(nClasses,1);
MCC_Text       = strings(nClasses,1);
AUC_Text       = strings(nClasses,1);

for k = 1:nClasses

    Precision_Text(k) = sprintf( ...
        '%.3f +/- %.3f', ...
        Precision_mean(k), ...
        Precision_SD(k));

    Recall_Text(k) = sprintf( ...
        '%.3f +/- %.3f', ...
        Recall_mean(k), ...
        Recall_SD(k));

    F1_Text(k) = sprintf( ...
        '%.3f +/- %.3f', ...
        F1_mean(k), ...
        F1_SD(k));

    MCC_Text(k) = sprintf( ...
        '%.3f +/- %.3f', ...
        MCC_mean(k), ...
        MCC_SD(k));

    AUC_Text(k) = sprintf( ...
        '%.3f +/- %.3f', ...
        AUC_mean(k), ...
        AUC_SD(k));

end


ReadableTable = table( ...
    uniqueTypes(:), ...
    round(Support_mean',1), ...
    Precision_Text, ...
    Recall_Text, ...
    F1_Text, ...
    MCC_Text, ...
    AUC_Text, ...
    'VariableNames', { ...
    'Subtype', ...
    'MeanSupport', ...
    'Precision', ...
    'Recall', ...
    'F1', ...
    'MCC', ...
    'AUC'});


fprintf('\n===== MEAN +/- SD PER-CLASS RESULTS =====\n');

disp(ReadableTable);


%% =========================================================
% FIND WEAKEST SUBTYPES BY F1
%% =========================================================

[~,sortIndexF1] = ...
    sort(F1_mean,'ascend','MissingPlacement','last');

fprintf('\n=========================================================\n');
fprintf(' WEAKEST SUBTYPES BY F1\n');
fprintf('=========================================================\n');

nWeak = min(5,nClasses);

for k = 1:nWeak

    c = sortIndexF1(k);

    fprintf('%d. %-8s F1 = %.3f +/- %.3f\n', ...
        k, ...
        uniqueTypes(c), ...
        F1_mean(c), ...
        F1_SD(c));

end


%% =========================================================
% FIND WEAKEST SUBTYPES BY RECALL
%% =========================================================

[~,sortIndexRecall] = ...
    sort(Recall_mean,'ascend','MissingPlacement','last');

fprintf('\n=========================================================\n');
fprintf(' WEAKEST SUBTYPES BY RECALL\n');
fprintf('=========================================================\n');

for k = 1:nWeak

    c = sortIndexRecall(k);

    fprintf('%d. %-8s Recall = %.3f +/- %.3f\n', ...
        k, ...
        uniqueTypes(c), ...
        Recall_mean(c), ...
        Recall_SD(c));

end


%% =========================================================
% PLOT PER-CLASS F1
% Bar = Mean
% Error bar = SD
% Value displayed above each bar
%% =========================================================

figure;

b = bar(1:nClasses, F1_mean, 'FaceColor', 'flat');

hold on;

% Error bars
errorbar( ...
    1:nClasses, ...
    F1_mean, ...
    F1_SD, ...
    'k', ...
    'LineStyle', 'none', ...
    'LineWidth', 1.2, ...
    'CapSize', 8);



xticks(1:nClasses);
xticklabels(uniqueTypes);
xtickangle(45);

xlabel('Subtype');
ylabel('F1 Score');

ylim([0 1.12]);
xlim([0 22]);

grid on;
box on;

hold off;


%% =========================================================
% PLOT PER-CLASS RECALL
% Bar = Mean
% Error bar = SD
% Value displayed above each bar
%% =========================================================

figure;

b = bar(1:nClasses, Recall_mean, 'FaceColor', 'flat');

hold on;

% Error bars
errorbar( ...
    1:nClasses, ...
    Recall_mean, ...
    Recall_SD, ...
    'k', ...
    'LineStyle', 'none', ...
    'LineWidth', 1.2, ...
    'CapSize', 8);



xticks(1:nClasses);
xticklabels(uniqueTypes);
xtickangle(45);

xlabel('Subtype');
ylabel('Recall');

ylim([0 1.12]);
xlim([0 22]);

grid on;
box on;

hold off;


%% =========================================================
% PLOT PER-CLASS PRECISION
% Bar = Mean
% Error bar = SD
% Value displayed above each bar
%% =========================================================

figure;

b = bar(1:nClasses, Precision_mean, 'FaceColor', 'flat');

hold on;

% Error bars
errorbar( ...
    1:nClasses, ...
    Precision_mean, ...
    Precision_SD, ...
    'k', ...
    'LineStyle', 'none', ...
    'LineWidth', 1.2, ...
    'CapSize', 8);



xticks(1:nClasses);
xticklabels(uniqueTypes);
xtickangle(45);

xlabel('Subtype');
ylabel('Precision');

ylim([0 1.12]);
xlim([0 22]);

grid on;
box on;

hold off;


%% =========================================================
% PLOT PER-CLASS MCC
% Bar = Mean
% Error bar = SD
% Value displayed above each bar
%% =========================================================

figure;

b = bar(1:nClasses, MCC_mean, 'FaceColor', 'flat');

hold on;

% Error bars
errorbar( ...
    1:nClasses, ...
    MCC_mean, ...
    MCC_SD, ...
    'k', ...
    'LineStyle', 'none', ...
    'LineWidth', 1.2, ...
    'CapSize', 8);



xticks(1:nClasses);
xticklabels(uniqueTypes);
xtickangle(45);

xlabel('Subtype');
ylabel('MCC');

ylim([0 1.12]);
xlim([0 22]);

grid on;
box on;

hold off;


%% =========================================================
% PLOT PER-CLASS AUC
% Bar = Mean
% Error bar = SD
% Value displayed above each bar
%% =========================================================

figure;

b = bar(1:nClasses, AUC_mean, 'FaceColor', 'flat');

hold on;

% Error bars
errorbar( ...
    1:nClasses, ...
    AUC_mean, ...
    AUC_SD, ...
    'k', ...
    'LineStyle', 'none', ...
    'LineWidth', 1.2, ...
    'CapSize', 8);

% Display mean value above each bar

xticks(1:nClasses);
xticklabels(uniqueTypes);
xtickangle(45);

xlabel('Subtype');
ylabel('AUC');

ylim([0 1.12]);
xlim([0 22]);

grid on;
box on;

hold off;
%% =========================================================
% NORMALIZED CONFUSION MATRIX
%
% Aggregate confusion matrix over all runs
%% =========================================================

C_total = sum(ConfusionMatrices,3);

rowSum = sum(C_total,2);

C_norm = zeros(size(C_total));

validRows = rowSum > 0;

C_norm(validRows,:) = ...
    C_total(validRows,:) ./ rowSum(validRows);


figure;

imagesc(C_norm);

colorbar;

clim([0 1]);

xticks(1:nClasses);

yticks(1:nClasses);

xticklabels(uniqueTypes);

yticklabels(uniqueTypes);

xtickangle(45);

xlabel('Predicted Class');

ylabel('True Class');

% title(sprintf( ...
%     'Aggregated Normalized Confusion Matrix (%d Runs)', ...
%     nRuns));


%% =========================================================
% DISPLAY NUMBERS IN CONFUSION MATRIX
%% =========================================================

for i = 1:nClasses

    for j = 1:nClasses
        if C_norm(i,j) >=0.2
        text( ...
            j, ...
            i, ...
            sprintf('%.2f',C_norm(i,j)), ...
            'HorizontalAlignment','center', ...
            'FontSize',8);
        end
    end

end


%% =========================================================
% OVERALL RUN-TO-RUN PERFORMANCE TABLE
%% =========================================================

RunResults = table( ...
    (1:nRuns)', ...
    Accuracy_all*100, ...
    BalancedAcc_all*100, ...
    MacroF1_all, ...
    WeightedF1_all, ...
    MCC_overall_all, ...
    Brier_all, ...
    'VariableNames', { ...
    'Run', ...
    'Accuracy_Percent', ...
    'BalancedAccuracy_Percent', ...
    'MacroF1', ...
    'WeightedF1', ...
    'MCC', ...
    'BrierScore'});


fprintf('\n=========================================================\n');
fprintf(' RUN-BY-RUN PERFORMANCE\n');
fprintf('=========================================================\n');

disp(RunResults);


%% =========================================================
% SAVE RESULTS
%% =========================================================

Results = struct();


%% Overall performance

Results.NumberOfRuns = nRuns;

Results.Accuracy_all = Accuracy_all;

Results.BalancedAccuracy_all = ...
    BalancedAcc_all;

Results.MacroF1_all = ...
    MacroF1_all;

Results.WeightedF1_all = ...
    WeightedF1_all;

Results.MCC_all = ...
    MCC_overall_all;

Results.BrierScore_all = ...
    Brier_all;


%% Overall mean and SD

Results.Accuracy_Mean = ...
    mean(Accuracy_all,'omitnan');

Results.Accuracy_SD = ...
    std(Accuracy_all,0,'omitnan');


Results.BalancedAccuracy_Mean = ...
    mean(BalancedAcc_all,'omitnan');

Results.BalancedAccuracy_SD = ...
    std(BalancedAcc_all,0,'omitnan');


Results.MacroF1_Mean = ...
    mean(MacroF1_all,'omitnan');

Results.MacroF1_SD = ...
    std(MacroF1_all,0,'omitnan');


Results.WeightedF1_Mean = ...
    mean(WeightedF1_all,'omitnan');

Results.WeightedF1_SD = ...
    std(WeightedF1_all,0,'omitnan');


Results.MCC_Mean = ...
    mean(MCC_overall_all,'omitnan');

Results.MCC_SD = ...
    std(MCC_overall_all,0,'omitnan');


Results.Brier_Mean = ...
    mean(Brier_all,'omitnan');

Results.Brier_SD = ...
    std(Brier_all,0,'omitnan');


%% Per-class results

Results.Subtypes = uniqueTypes;

Results.Support_all = Support_all;

Results.Precision_all = Precision_all;

Results.Recall_all = Recall_all;

Results.F1_all = F1_all;

Results.MCC_perClass_all = MCC_all;

Results.AUC_all = AUC_all;


%% Per-class mean

Results.Precision_Mean = Precision_mean;

Results.Recall_Mean = Recall_mean;

Results.F1_Mean = F1_mean;

Results.MCC_perClass_Mean = MCC_mean;

Results.AUC_Mean = AUC_mean;


%% Per-class SD

Results.Precision_SD = Precision_SD;

Results.Recall_SD = Recall_SD;

Results.F1_SD = F1_SD;

Results.MCC_perClass_SD = MCC_SD;

Results.AUC_SD = AUC_SD;


%% Confusion matrices

Results.ConfusionMatrices = ...
    ConfusionMatrices;

Results.AggregatedConfusionMatrix = ...
    C_total;

Results.NormalizedAggregatedConfusionMatrix = ...
    C_norm;


%% Save MAT

save( ...
    'RY_GC_CNN_RobustResults.mat', ...
    'Results');


%% =========================================================
% SAVE CSV FILES
%% =========================================================

writetable( ...
    PerClassResults, ...
    'RY_GC_CNN_PerClassResults.csv');


writetable( ...
    ReadableTable, ...
    'RY_GC_CNN_PerClass_Mean_SD.csv');


writetable( ...
    RunResults, ...
    'RY_GC_CNN_RunResults.csv');


%% =========================================================
% FINAL MESSAGE
%% =========================================================

fprintf('\n=========================================================\n');
fprintf(' RESULTS SAVED\n');
fprintf('=========================================================\n');

fprintf('MAT file:\n');
fprintf('  RY_GC_CNN_RobustResults.mat\n\n');

fprintf('CSV files:\n');
fprintf('  RY_GC_CNN_PerClassResults.csv\n');
fprintf('  RY_GC_CNN_PerClass_Mean_SD.csv\n');
fprintf('  RY_GC_CNN_RunResults.csv\n');

fprintf('\nTotal execution time: %.2f minutes\n',toc/60);

fprintf('\n=========================================================\n');
fprintf(' DONE\n');
fprintf('=========================================================\n');

%%%
%% =========================================================
% OVERALL PERFORMANCE - MEAN +/- SD BAR PLOT
% 50 repeated runs
%% =========================================================

% Calculate mean values
Mean_Accuracy = Results.Accuracy_Mean;
Mean_BalancedAccuracy = Results.BalancedAccuracy_Mean;
Mean_MacroF1 = Results.MacroF1_Mean;
Mean_WeightedF1 = Results.WeightedF1_Mean;
Mean_MCC = Results.MCC_Mean;
Precision_run = mean(Results.Precision_all,2);
Mean_Precision = mean(Precision_run);
AUC_run = mean(Results.AUC_all, 2);
Mean_AUC = mean(AUC_run);

% Calculate standard deviations
SD_Accuracy = Results.Accuracy_SD;
SD_BalancedAccuracy = Results.BalancedAccuracy_SD;
SD_MacroF1 = Results.MacroF1_SD;
SD_WeightedF1 = Results.WeightedF1_SD;
SD_MCC = Results.MCC_SD;
SD_Precision = std(Precision_run);
SD_AUC = std(AUC_run);




%% =========================================================
% ARRANGE VALUES FOR PLOT
%% =========================================================

MeanValues = [ ...
    Mean_Accuracy, ...
    Mean_AUC,...
    Mean_BalancedAccuracy, ...
    Mean_Precision,...
    Mean_MacroF1, ...
    Mean_MCC];

SDValues = [ ...
    SD_Accuracy, ...
    SD_AUC,...
    SD_BalancedAccuracy, ...
    SD_Precision,...
    SD_MacroF1, ...
    SD_MCC];


Properties = { ...
    'Accuracy', ...
    'AUC', ...
    'Recall', ...
    'Precision', ...
    'F1 score', ...
    'MCC'};


%% =========================================================
% BAR PLOT
%% =========================================================

figure;

bar(1:numel(MeanValues), MeanValues);

hold on;


%% =========================================================
% ERROR BARS
%% =========================================================

errorbar( ...
    1:numel(MeanValues), ...
    MeanValues, ...
    SDValues, ...
    'k', ...
    'LineStyle', 'none', ...
    'LineWidth', 1.5, ...
    'CapSize', 9);


%% =========================================================
% AXIS SETTINGS
%% =========================================================

xticks(1:numel(Properties));

xticklabels(Properties);

xtickangle(30);

xlabel('Performance Metric');

ylabel('Score (%)');

xlim([0.4 numel(Properties)+0.6]);

ylim([0 1]);

grid on;

box on;

hold off;

