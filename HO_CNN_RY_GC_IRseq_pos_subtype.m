%% =========================================================
%  CNN + BAYES OPT (3 CHANNEL: POSITION + GC SKEW + FULL SKEW)
%% =========================================================

clear; clc;

%% ================== PARALLEL ==================
if isempty(gcp('nocreate'))
    parpool(10);
end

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

%% ================== BUILD DATA (3-CHANNEL) ==================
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

        % % ===== GC SKEW =====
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
        %             ir_num(k) = -0.5;
        % 
        %         case 'G'
        %             ir_num(k) = 0.5;
        % 
        %         case 'T'
        %             ir_num(k) = -1;
        % 
        %         otherwise
        %             ir_num(k) = 0;
        %     end
        % end

        %% ===== POSITION =====
        pos = linspace(0,1,L);

        %% ===== FINAL INPUT =====
        % X{end+1,1} = [pos; skew_gc; skew_full; ir_num];
         % X{end+1,1} = [skew_gc; skew_full; ir_num];
         % X{end+1,1} = [skew_gc; skew_full];
         % X{end+1,1} = [skew_full; skew_at];
         X{end+1,1} = [skew_gc; skew_full];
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

%% ================== BAYES OPT VARIABLES ==================
optimVars = [

optimizableVariable('F1',[16 64],'Type','integer')
optimizableVariable('F2',[32 128],'Type','integer')
optimizableVariable('F3',[64 256],'Type','integer')

optimizableVariable('K1',[3 15],'Type','integer')
optimizableVariable('K2',[3 15],'Type','integer')
optimizableVariable('K3',[10 15],'Type','integer')

optimizableVariable('Dropout',[0.1 0.5])
optimizableVariable('Alpha',[0.5 1])
% optimizableVariable('Alpha',[0.99 0.999])
optimizableVariable('LR',[1e-6 8e-2],'Transform','log')
optimizableVariable('L2',[1e-8 5e-4],'Transform','log')
];

ObjFcn = @(optVars)evaluateCNN3D(optVars, X_train, Y_train, classes, minLen);

%% ================== RUN OPTIMIZATION ==================
results = bayesopt(ObjFcn, optimVars, ...
    'MaxObjectiveEvaluations', 150, ...
    'UseParallel', true);

bestParams = bestPoint(results);

%% ================== FINAL MODEL ==================

% Class weights
classWeights = zeros(numel(classes),1);
for i = 1:numel(classes)
    c = classes(i);
    classWeights(i) = numel(y_train) / (sum(y_train == c).^bestParams.Alpha);
end
classWeights = classWeights / mean(classWeights);
%%%%%%%%%%%%%
% beta = 0.999;  % tune between 0.99–0.9999

% classWeights = zeros(numel(classes),1);
% 
% for i = 1:numel(classes)
%     n_i = sum(y_train == classes(i));
%     classWeights(i) = (1 - bestParams.Alpha) / (1 - bestParams.Alpha^n_i);
% end
% 
% classWeights = classWeights / mean(classWeights);
%%%%%%%%%


layers = [

sequenceInputLayer(3,'MinLength',minLen)

convolution1dLayer(bestParams.K1, bestParams.F1, 'Padding','same')
batchNormalizationLayer
reluLayer

convolution1dLayer(bestParams.K2, bestParams.F2, 'Padding','same')
batchNormalizationLayer
reluLayer

convolution1dLayer(bestParams.K3, bestParams.F3, 'Padding','same')
batchNormalizationLayer
reluLayer

% globalAveragePooling1dLayer
globalMaxPooling1dLayer

dropoutLayer(bestParams.Dropout)

fullyConnectedLayer(nClasses)
softmaxLayer

classificationLayer( ...
'Classes', categorical(classes), ...
'ClassWeights', classWeights)
];

options = trainingOptions('adam', ...
    'MaxEpochs',100, ...
    'MiniBatchSize',64, ...
    'InitialLearnRate',bestParams.LR, ...
    'L2Regularization',bestParams.L2, ...
    'Shuffle','every-epoch', ...
    'ValidationData',{X_val,Y_val},...
    'ValidationFrequency',30,...
    'ValidationPatience',15,...
    'ExecutionEnvironment','cpu', ...
    'Verbose',false, ...
    'Plots','training-progress');

net = trainNetwork(X_train, Y_train, layers, options);

%% ================== FINAL EVALUATION ==================
YPred = classify(net, X_test);
score = predict(net, X_test);

y_pred = double(YPred) - 1;
accuracy = mean(y_pred == y_test);

fprintf('\nFINAL Accuracy (3D): %.2f%%\n', accuracy*100);

%% ================== CONFUSION MATRIX ==================
C = confusionmat(y_test, y_pred);

TP = diag(C);
FP = sum(C,1)' - TP;
FN = sum(C,2) - TP;

precision = TP ./ (TP + FP);
recall    = TP ./ (TP + FN);

precision(isnan(precision)) = 0;
recall(isnan(recall)) = 0;

F1 = 2*(precision.*recall)./(precision+recall);
F1(isnan(F1)) = 0;

weightedF1 = sum(F1 .* sum(C,2)) / sum(C(:));

macroF1 = mean(F1);
balanced_accuracy = mean(recall);

fprintf('\n===== FINAL PERFORMANCE =====\n');
fprintf('Accuracy          : %.2f %%\n', accuracy*100);
fprintf('Balanced Accuracy : %.2f %%\n', balanced_accuracy*100);
fprintf('Macro-F1          : %.3f\n', macroF1);
fprintf('Weighted F1       : %.3f\n', weightedF1);

%% =========================================================
% OBJECTIVE FUNCTION (UNCHANGED LOGIC)
%% =========================================================
function objective = evaluateCNN3D(optVars, X, Y, classes, minLen)

cv = cvpartition(Y,'KFold',3);

acc_all = zeros(cv.NumTestSets,1);
macroF1_all = zeros(cv.NumTestSets,1);
rec_all = zeros(cv.NumTestSets,1);
mcc_all = zeros(cv.NumTestSets,1);
min_F1 = zeros(cv.NumTestSets,1);
pre_all = zeros(cv.NumTestSets,1);
weightedF1 = zeros(cv.NumTestSets,1);

for i = 1:cv.NumTestSets

    Xtr = X(training(cv,i));
    Ytr = Y(training(cv,i));

    Xval = X(test(cv,i));
    Yval = Y(test(cv,i));

    ytr_num = double(Ytr) - 1;

    %% CLASS WEIGHTS
    cw = zeros(numel(classes),1);
    for j = 1:numel(classes)
        c = classes(j);
        cw(j) = numel(ytr_num) / (sum(ytr_num == c).^optVars.Alpha);
    end
    cw = cw / mean(cw);

    %% CNN
    layers = [

    sequenceInputLayer(2,'MinLength',minLen)

    convolution1dLayer(optVars.K1, optVars.F1, 'Padding','same')
    batchNormalizationLayer
    reluLayer

    convolution1dLayer(optVars.K2, optVars.F2, 'Padding','same')
    batchNormalizationLayer
    reluLayer

    convolution1dLayer(optVars.K3, optVars.F3, 'Padding','same')
    batchNormalizationLayer
    reluLayer

    % globalAveragePooling1dLayer
    globalMaxPooling1dLayer
    dropoutLayer(optVars.Dropout)

    fullyConnectedLayer(numel(classes))
    softmaxLayer

    classificationLayer( ...
    'Classes', categorical(classes), ...
    'ClassWeights', cw)
    ];

    options = trainingOptions('adam', ...
        'MaxEpochs',50, ...
        'MiniBatchSize',64, ...
        'InitialLearnRate',optVars.LR, ...
        'L2Regularization',optVars.L2, ...
        'Shuffle','every-epoch', ...
        'ValidationFrequency',30, ...
        'ValidationPatience',15, ...
        'ExecutionEnvironment','cpu', ...
        'Verbose',false);

    net = trainNetwork(Xtr, Ytr, layers, options);

    %% VALIDATION
    YPred = classify(net, Xval);

    y_pred = double(YPred) - 1;
    y_true = double(Yval) - 1;

    C = confusionmat(y_true, y_pred);

    %% METRICS
    acc_all(i) = mean(y_pred == y_true);

    TP = diag(C);
    FP = sum(C,1)' - TP;
    FN = sum(C,2) - TP;

    precision = TP ./ (TP + FP);
    recall    = TP ./ (TP + FN);

    precision(isnan(precision)) = 0;
    recall(isnan(recall)) = 0;

    F1 = 2*(precision .* recall) ./ (precision + recall);
    F1(isnan(F1)) = 0;

    macroF1_all(i) = mean(F1);
    rec_all(i) = mean(recall);
    pre_all(i) = mean(precision);

    weightedF1(i) = sum(F1 .* sum(C,2)) / sum(C(:));
    
    min_F1_score = sort(F1);
    min_F1(i) = mean(min_F1_score(1:5));

    %% MCC
    t_k = sum(C,1)';
    p_k = sum(C,2);
    c = sum(diag(C));
    s = sum(C(:));

    den = sqrt((s^2 - sum(t_k.^2))*(s^2 - sum(p_k.^2)));

    if den < 1e-12
        mcc_all(i) = 0;
    else
        mcc_all(i) = (c*s - sum(t_k .* p_k)) / den;
    end
end

%% OBJECTIVE 
% objective = -(0.6*mean(macroF1_all) + 0.4*min(rec_all));
% objective = -min(rec_all);
objective = -(0.7*mean(weightedF1) + 0.3*mean(min_F1));
% objective = -(0.5*mean(pre_all) + 0.5*mean(rec_all));
end