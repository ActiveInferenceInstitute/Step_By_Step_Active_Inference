function run_spm_reference(author, spm_root, out_dir, suite, seed)
% Run published SPM code with a controlled seed and save portable witnesses.
% See docs/reproducibility/numerical-parity.md for the required source revisions and checksums.
if nargin < 4
    suite = 'all';
end
if nargin < 5
    seed = 20220204;
end
if ~any(strcmp(suite, {'all', 'flat', 'auditory', 'fitting'}))
    error('Expected suite all, flat, auditory, or fitting.');
end
addpath(spm_root, fullfile(spm_root, 'toolbox', 'DEM'));
addpath(author, '-begin');
if ~strcmp(which('spm_MDP_VB_X_tutorial'), fullfile(author, 'spm_MDP_VB_X_tutorial.m'))
    error('The reference solver did not resolve to the supplied author checkout.');
end
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end
metadata = struct('schema', 1, 'runtime', version, 'architecture', computer, ...
    'author_revision', '20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb', ...
    'spm_revision', '3085dac00ac804adb190a7e82c6ef11866c8af02', ...
    'seed', seed);
if exist('OCTAVE_VERSION', 'builtin')
    metadata.engine = 'GNU Octave';
    metadata.constructor = 'published arithmetic with explicit MATLAB matrix column separators';
else
    metadata.engine = 'MATLAB';
    metadata.constructor = 'verbatim published constructor';
end

if any(strcmp(suite, {'all', 'flat', 'fitting'}))
    flat_input = flat_model(author);
end
if any(strcmp(suite, {'all', 'flat'}))
    cue = flat_input;
    cue.u = [1 1; 2 3];
    cue.o = [1 2 1; 1 1 3; 1 2 3];
    cue.s = [1 1 1; 1 2 3];
    loss = set_preferences(flat_input, 8);
    loss.u = [1 1; 4 1];
    loss.o = [1 1 1; 1 2 1; 1 4 1];
    loss.s = [1 1 1; 1 4 1];
    records = {
        capture(cue, 'explore-averse', metadata.seed);
        capture(loss, 'explore-seeking', metadata.seed);
        capture(learning_input(flat_input, 3, 30, 0), 'learning-rs3', metadata.seed);
        capture(learning_input(flat_input, 4, 30, 0), 'learning', metadata.seed);
        capture(learning_input(flat_input, 3, 32, 4), 'reversal-rs3', metadata.seed);
        capture(learning_input(flat_input, 4, 32, 4), 'reversal', metadata.seed);
    };
    for i = 1:2
        [voltage, rates] = spm_MDP_VB_LFP(records{i}.trials, [], 1);
        records{i}.firing = spm_cat(rates);
        records{i}.lfp = spm_cat(voltage);
        records{i}.spectral = sum(abs(spm_wft(records{i}.lfp, (4:32)/4, 16)), 3);
    end
    save(fullfile(out_dir, 'flat.mat'), 'flat_input', 'records', 'metadata', '-v7');
end
if any(strcmp(suite, {'all', 'auditory'}))
    auditory_input = auditory_model(author);
    standard = repmat(auditory_input, 1, 10);
    [standard.s] = deal(3);
    deviant = standard;
    deviant(10).s = 1;
    control = standard;
    [control.s] = deal(1);
    records = {capture(standard, 'auditory-standard', metadata.seed);
        capture(deviant, 'auditory-deviant', metadata.seed);
        capture(control, 'auditory-control', metadata.seed)};
    for i = 1:numel(records)
        record = records{i};
        for trial = [1, numel(record.trials)]
            [upper, lower, epochs] = spm_MDP_VB_ERP_tutorial(record.trials(trial), 1);
            record.waveforms(trial).upper = upper;
            record.waveforms(trial).lower = lower;
            record.waveforms(trial).epochs = epochs;
        end
        records{i} = record;
    end
    save(fullfile(out_dir, 'auditory.mat'), 'auditory_input', 'records', 'metadata', '-v7');
end
if any(strcmp(suite, {'all', 'fitting'}))
    fit = fitting_witness(flat_input, metadata.seed);
    save(fullfile(out_dir, 'fitting.mat'), 'fit', 'metadata', '-v7');
end
end

function result = flat_model(author)
% Evaluate the pinned author's model construction only. The source
% preamble shuffles rng and the following sections render plots.
source = fullfile(author, 'Step_by_Step_AI_Guide.m');
constructor = read_lines(source, 45, 631);
if exist('OCTAVE_VERSION', 'builtin')
    constructor = strrep(constructor, 'pHA 1-pHA', 'pHA, (1-pHA)');
    constructor = strrep(constructor, '1-pHA pHA', '(1-pHA), pHA');
    constructor = strrep(constructor, 'pWin 1-pWin', 'pWin, (1-pWin)');
    constructor = strrep(constructor, '1-pWin pWin', '(1-pWin), pWin');
end
eval(constructor);
result = mdp;
end

function result = auditory_model(author)
source = fullfile(author, 'Step_by_Step_Hierarchical_Model.m');
eval(read_lines(source, 20, 237));
result = mdp;
end

function result = read_lines(path, first, last)
raw = fileread(path);
lines = regexp(raw, '\r\n|\n|\r', 'split');
if length(lines) < last
    error('Reference source is shorter than its pinned section.');
end
result = strjoin(lines(first:last), sprintf('\n'));
end

function model = set_preferences(model, rs)
model.C{2}(3, :) = [0, rs, rs / 2];
end

function model = learning_input(base, rs, count, reversal_after)
model = repmat(set_preferences(base, rs), 1, count);
if reversal_after > 0
    for trial = (reversal_after + 1):count
        model(trial).D{1} = [0; 1];
    end
end
end

function result = capture(model, id, seed)
% Restore the same stream before solving. Locate the subsequent draw to get
% an exact cross-runtime tape without changing any draw in the solver.
rng(seed, 'twister');
tape = rand(16384, 1);
rng(seed, 'twister');
result = struct('id', id, 'seed', seed, 'trials', spm_MDP_VB_X_tutorial(model));
tail = find(tape == rand());
if numel(tail) ~= 1
    error('Reference solver did not leave the expected uniform RNG stream.');
end
result.uniforms = tape(1:tail - 1);
end

function output = fitting_witness(base, seed)
% The original objective passes observations alone to the MDP. A separate
% observed-action replay isolates the effect of conditioning on the actions.
generating = learning_input(base, 6, 32, 4);
[generating.alpha] = deal(4);
reference = capture(generating, 'fit-generation', seed);
observed = reference.trials(1:8);
U = {observed.o};
Y = {observed.u};
configurations = [4, 6, 0.5; 16, 5, 0.5; 8, 4, 0.25; 0.5, 5, 0.5];
for i = 1:size(configurations, 1)
    model = set_preferences(base, configurations(i, 2));
    model.alpha = configurations(i, 1);
    model.eta = configurations(i, 3);
    trials = repmat(model, 1, numel(U));
    [trials.o] = deal(U{:});
    outcome_only = capture(trials, 'outcome-only', seed);
    [trials.u] = deal(Y{:});
    conditioned = capture(trials, 'action-conditioned', seed);
    grid(i).parameters = configurations(i, :);
    grid(i).outcome_only = outcome_only;
    grid(i).conditioned = conditioned;
    grid(i).outcome_only_score = action_score(outcome_only.trials, Y);
    grid(i).conditioned_score = action_score(conditioned.trials, Y);
end
output = struct('seed', seed, 'generator', reference, 'observations', {U}, ...
    'actions', {Y}, 'replays', grid);
end

function value = action_score(trials, actions)
value = 0;
for i = 1:numel(trials)
    for t = 1:size(actions{i}, 2)
        value = value + log(trials(i).P(1, actions{i}(2, t), t) + eps);
    end
end
end
