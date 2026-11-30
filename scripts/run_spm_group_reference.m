function run_spm_group_reference(spm_root, out_path, figure17_path)
% Capture seeded SPM12 r7771 automated BMR and stochastic BMA witnesses.
% Paths are absolute. Source checkouts are read only. A scratch copy of
% spm_dcm_bmr_all skips graphics. Passive recorders keep source arithmetic
% and builtin RNG order intact.
original_path = path;
original_directory = pwd;
scratch = tempname();
mkdir(scratch);
addpath(spm_root, '-begin');
old_cmdline = spm_get_defaults('cmdline');
cleanup = onCleanup(@() close_scratch(scratch, original_directory, original_path, old_cmdline)); %#ok<NASGU>
spm_get_defaults('cmdline', true);
cd(scratch);
install_recorders(spm_root, scratch);
if nargin == 3
    install_figure17_reduction_recorder(spm_root,scratch);
end
addpath(scratch, '-begin');

metadata = struct('runtime', version, 'architecture', computer, ...
    'spm_revision', '3085dac00ac804adb190a7e82c6ef11866c8af02', ...
    'entry_point', 'spm_dcm_peb_bmc(PEB)', ...
    'graphics_adapter', 'Disable BMR figures and enable PEB and BMC headless switches.', ...
    'rng_adapter', 'Record builtin rand and randn outputs without changing draw order.', ...
    'seeds', [20220204, 7], 'rng', 'twister');
if exist('OCTAVE_VERSION', 'builtin')
    metadata.engine = 'GNU Octave';
    metadata.scratch_adapter = 'Restrict missing spm_unlink MEX to tmp.mat in private scratch.';
else
    metadata.engine = 'MATLAB';
end
[metadata.spm, metadata.spm_release] = spm('Ver', '', 1);
assert(strcmp(metadata.spm_release, '7771'));
if nargin == 3
    assert(strcmp(which('spm_log_evidence_reduce'),fullfile(scratch,'spm_log_evidence_reduce.m')), ...
        'The passive Figure 17 reduction recorder did not activate.');
    figure17 = load(figure17_path, 'cohorts', 'metadata');
    assert(strcmp(figure17.metadata.engine, metadata.engine) && ...
        strcmp(figure17.metadata.runtime, metadata.runtime) && ...
        strcmp(figure17.metadata.architecture, metadata.architecture) && ...
        strcmp(figure17.metadata.spm_revision, metadata.spm_revision), ...
        'The source Figure 17 cohort and group engine identities differ.');
    metadata = rmfield(metadata,'seeds');
    metadata.seed = figure17.metadata.seed;
    metadata.author_revision = figure17.metadata.author_revision;
    metadata.figure17_reduction_diagnostics = ['Retain literal SPM reduction evidence and ', ...
        'record a factored log determinant diagnostic without changing the stock BMA inputs.'];
    if isfield(figure17.metadata,'stream_layout')
        metadata.stream_layout = figure17.metadata.stream_layout;
    else
        metadata.stream_layout = 'source_continuous';
    end
    if isfield(figure17.metadata,'group_seed')
        metadata.group_seed = figure17.metadata.group_seed;
    end
    reference = figure17_group(figure17.cohorts, metadata.seed);
    save(out_path, 'reference', 'metadata', '-v7');
    return
end

reference.cases.exhaustive_peb = small_peb();
reference.cases.greedy_twelve = large_posterior();
reference.cases.tutorial_nine = tutorial_peb();
case_ids = fieldnames(reference.cases);
for index = 1:numel(case_ids)
    id = case_ids{index};
    for seed = metadata.seeds
        seed_id = sprintf('seed_%d', seed);
        reference.cases.(id).runs.(seed_id) = ...
            capture(reference.cases.(id).PEB, seed);
    end
    runs = reference.cases.(id).runs;
    assert(isequal(runs.seed_20220204.BMR, runs.seed_7.BMR));
end
save(out_path, 'reference', 'metadata', '-v7');
end

function result = figure17_group(cohorts, seed)
subjects = cohorts.three;
count = numel(subjects);
assert(count == 6, 'The Figure 17 group requires all six three-parameter fits.');
GCM_PEB = cell(count,1);
for index = 1:count
    subject = subjects{index};
    GCM_PEB{index} = struct('M',struct('pE',subject.prior,'pC',subject.prior_covariance), ...
        'Ep',subject.posterior,'Cp',subject.covariance,'F',subject.evidence);
end

% Source guide lines 1383–1409 select this order, default fields, and design.
rng(cohorts.group_rng_before);
M = struct('alpha',1,'beta',16,'hE',0,'hC',1/16,'Q','all','noplot',true);
M.X = ones(count,1);
for index = 1:count
    if index < (count/2)+1
        M.X(index,2) = 1;
    else
        M.X(index,2) = -1;
    end
end
age_normals = randn(size(M.X,1),1);
ages = 30 + 5.*age_normals;
M.X(:,3) = ages;
M.X(:,2) = detrend(M.X(:,2),'constant');
M.X(:,3) = detrend(M.X(:,3),'constant');
fit = spm_dcm_peb(GCM_PEB,M);
fit.Xnames = {'Mean','Group','Age'};
result = struct('PEB',fit,'ages',ages,'age_normals',age_normals,'design',M.X, ...
    'rng_before_average',rng,'run',capture(fit,seed,true));
end

function result = small_peb()
prior = [log(16), log(5)];
offsets = [0.15 -0.25; 0.21 -0.20; 0.16 -0.14; 0.12 -0.19; ...
    -0.11 0.11; -0.19 0.14; -0.15 0.21; -0.09 0.16];
variances = [0.05 0.09; 0.07 0.08; 0.09 0.10; 0.06 0.11; ...
    0.05 0.06; 0.08 0.10; 0.07 0.12; 0.06 0.08];
age = [22; 29; 35; 33; 24; 31; 37; 47];
result = fit_group(prior, offsets, variances, age, {'alpha', 'rs'});
end

function result = tutorial_peb()
% The same first-level summaries as the fixed-mask tutorial PEB witness.
prior = [log(16), log(5), 0];
offsets = [0.15 -0.25 0.06; 0.21 -0.20 0.15; 0.16 -0.14 0.03; ...
    -0.11 0.11 -0.03; -0.19 0.14 -0.12; -0.15 0.21 -0.05];
variances = [0.05 0.09 0.11; 0.07 0.08 0.06; 0.09 0.10 0.07; ...
    0.05 0.06 0.13; 0.08 0.10 0.11; 0.07 0.12 0.05];
age = [22; 29; 35; 24; 37; 47];
result = fit_group(prior, offsets, variances, age, {'alpha', 'rs', 'eta'});
end

function result = fit_group(prior, offsets, variances, age, names)
subject_count = size(offsets, 1);
parameter_count = numel(prior);
prior_covariance = eye(parameter_count) / 4;
positions = offsets + repmat(prior, subject_count, 1);
half = subject_count / 2;
design = [ones(subject_count,1), [ones(half,1); -ones(half,1)], age - mean(age)];
log_evidence = -4 * ones(subject_count,1);
first_prior = cell2struct(num2cell(prior), names, 2);
covariances = zeros(parameter_count, parameter_count, subject_count);
subjects = cell(subject_count, 1);
for subject = 1:subject_count
    covariances(:,:,subject) = diag(variances(subject,:));
    subjects{subject} = struct('M', struct('pE', first_prior, 'pC', prior_covariance), ...
        'Ep', cell2struct(num2cell(positions(subject,:)), names, 2), ...
        'Cp', covariances(:,:,subject), 'F', log_evidence(subject));
end
settings = struct('X', design, 'beta', 16, 'hE', 0, 'hC', 1/16, 'Q', 'all', 'noplot', true);
fit = spm_dcm_peb(subjects, settings, names);
result = struct('PEB', fit, 'positions', positions, 'covariances', covariances, ...
    'design', design, 'prior', prior, 'prior_covariance', prior_covariance, ...
    'log_evidence', log_evidence);
end

function result = large_posterior()
% Three weak effects among twelve leave nine eligible effects after the
% first pass. This exercises re-ranking with >8 effects still in play.
positions = [1.6; -1.15; 0.028; 0.85; -1.72; 0.015; ...
    -1.32; 0.72; 1.42; -0.91; -0.021; 1.21];
prior_covariance = diag(linspace(0.21, 0.29, numel(positions)));
coupling = linspace(0.2, 1, numel(positions))';
posterior_covariance = diag(linspace(0.038, 0.052, numel(positions))) ...
    + 0.0003 * (coupling * coupling');
model = struct('pE', zeros(size(positions)), 'pC', prior_covariance);
fit = struct('M', model, 'Ep', reshape(positions, 3, 4), 'Cp', posterior_covariance);
result = struct('PEB', fit);
end

function result = capture(fit, seed, use_current_rng)
global step_by_step_group_witness
step_by_step_group_witness = struct('rankings', {{}}, 'search', {{}}, 'winners', {{}}, ...
    'model_masks', [], 'uniforms', [], 'selected', [], 'normals', {{}});
if nargin < 3 || ~use_current_rng
    rng(seed, 'twister');
end
before = rng;
[BMA, BMR] = spm_dcm_peb_bmc(fit);
after = rng;
data = step_by_step_group_witness;
% Octave's MAT writer represents sparse logical arrays differently across
% readers. Store the same 0/1 masks in dense numeric form.
BMR.K = full(double(BMR.K));
BMA.Ep = full(BMA.Ep);
BMA.Cp = full(BMA.Cp);
BMA.Pp = full(BMA.Pp);
assert(numel(data.uniforms) == 1000 && numel(data.normals) == 1000);
assert(numel(data.selected) == 1000 && size(data.samples, 2) == 1000);
assert(size(data.model_masks, 1) == numel(data.models) && ...
    numel(data.weights) == numel(data.models));
if nargin == 3 && use_current_rng
    assert(isfield(data,'reductions') && numel(data.reductions) == numel(data.models));
end
% Reproduce the same builtin calls without SPM in the loop. Exact matching
% confirms that model selection and Gaussian sampling exhaust the RNG tape.
rng(before);
for draw = 1:numel(data.uniforms)
    assert(rand() == data.uniforms(draw));
    assert(isequal(randn(1, numel(data.normals{draw})), data.normals{draw}));
end
rng(after);
data.normal_lengths = cellfun(@numel, data.normals);
data.normal_tape = [data.normals{:}];
result = struct('seed', seed, 'BMA', BMA, 'BMR', BMR, 'witness', data);
clear global step_by_step_group_witness
end

function install_recorders(spm_root, scratch)
newline_text = sprintf('\n');
s = source_text(spm_root, 'spm_dcm_bmr_all');
s = replace_once(s, '%-specification of null prior covariance', ...
    ['global step_by_step_group_witness' newline_text ...
    '%-specification of null prior covariance']);
s = replace_once(s, '[z,i] = sort(-Z);', ...
    ['step_by_step_group_witness.rankings{end+1} = struct(''keep'',C,''k'',k,''F'',Z);' ...
      newline_text '        [z,i] = sort(-Z);']);
s = replace_once(s, 'if G(1) - G(end) > nmax && nparam > nmax', ...
    ['step_by_step_group_witness.search{end+1} = struct(''keep'',C,''k'',k,' ...
    '''K'',full(double(K)),''F'',G,''phase'',j,''nmax'',nmax);' newline_text ...
    '        if G(1) - G(end) > nmax && nparam > nmax']);
s = replace_once(s, 'C(k(K(i,:))) = 0;', ...
    ['keep_before_selection = C;' newline_text '    C(k(K(i,:))) = 0;' newline_text ...
    '    step_by_step_group_witness.winners{end+1} = struct(''before'',keep_before_selection,' ...
    '''after'',C,''k'',k,''index'',i,''P'',p);']);
s = replace_once(s, 'if nmax <= 8', 'if false && nmax <= 8');
s = replace_once(s, ['spm_figure(''Getwin'',''BMR - all'');' newline_text], '');
s = replace_once(s, 'BMA{end + 1} = struct(''Ep'',Ep,''Cp'',Cp,''F'',F);', ...
    ['BMA{end + 1} = struct(''Ep'',Ep,''Cp'',Cp,''F'',F);' newline_text ...
    '        step_by_step_group_witness.model_masks(end+1,:) = s(:)'';']);
s = replace_section(s, 'subplot(3,2,3), spm_plot_ci', ...
    '%-Save Bayesian parameter average', ['Np = length(i);' newline_text newline_text]);
s = replace_once(s, 'if Np < 32', 'if false && Np < 32');
write_source(scratch, 'spm_dcm_bmr_all', s);

s = source_text(spm_root, 'spm_dcm_bma');
s = replace_once(s, '% defaults', ['global step_by_step_group_witness' newline_text '% defaults']);
s = replace_once(s, 'DCM   = post;', ...
    ['DCM   = post;' newline_text '    step_by_step_group_witness.models = post;']);
s = replace_once(s, 'Np = length(params(firstsub).model(firstmod).vEp);', ...
    ['Np = length(params(firstsub).model(firstmod).vEp);' newline_text ...
    'assert(~rfx && Nsub == 1);' newline_text ...
    'step_by_step_group_witness.weights = post(:);' newline_text ...
    'step_by_step_group_witness.eigenvalues = [params(1).model.dCp];' newline_text ...
    'step_by_step_group_witness.eigenvectors = cat(3,params(1).model.vCp);']);
s = replace_once(s, 'Ep_avg     = mean(Ep,2);', ...
    ['step_by_step_group_witness.samples = Ep;' newline_text 'Ep_avg     = mean(Ep,2);']);
s = replace_once(s, 'bma        = BMA;', ...
    ['step_by_step_group_witness.mixture = BMA;' newline_text '    bma        = BMA;']);
write_source(scratch, 'spm_dcm_bma', s);

s = source_text(spm_root, 'spm_multrnd');
s = replace_once(s, 'cp = [0; cumsum(p(:))];', ...
    ['global step_by_step_group_witness' newline_text 'cp = [0; cumsum(p(:))];']);
s = replace_once(s, 'm(n) = find(rand > cp, 1, ''last'');', ...
    ['uniform_value = rand;' newline_text '    m(n) = find(uniform_value > cp, 1, ''last'');' newline_text ...
    '    step_by_step_group_witness.uniforms(end+1) = uniform_value;' newline_text ...
    '    step_by_step_group_witness.selected(end+1) = m(n);']);
write_source(scratch, 'spm_multrnd', s);

s = source_text(spm_root, 'spm_normrnd');
s = replace_once(s, 'proj = randn(N,length(deig)) * diag(sqrt(deig));', ...
    ['global step_by_step_group_witness' newline_text ...
    'normal_values = randn(N,length(deig));' newline_text ...
    'step_by_step_group_witness.normals{end+1} = normal_values(:)'';' newline_text ...
    'proj = normal_values * diag(sqrt(deig));']);
write_source(scratch, 'spm_normrnd', s);

if exist('OCTAVE_VERSION', 'builtin')
    write_source(scratch, 'spm_unlink', sprintf(['function spm_unlink(path)\n' ...
        'assert(strcmp(path, ''tmp.mat''));\n' ...
        'if exist(path, ''file''), delete(path); end\nend\n']));
end
end

function install_figure17_reduction_recorder(spm_root,scratch)
newline_text = sprintf('\n');
s = source_text(spm_root, 'spm_log_evidence_reduce');
s = replace_once(s, 'qP    = spm_inv(qC,TOL);', ...
    ['global step_by_step_group_witness' newline_text ...
    'pC_projected = pC;' newline_text 'qP    = spm_inv(qC,TOL);']);
s = replace_once(s, 'F     = F/2;', ...
    ['F     = F/2;' newline_text ...
    'if isstruct(step_by_step_group_witness)' newline_text ...
    '    if ~isfield(step_by_step_group_witness,''reductions'')' newline_text ...
    '        step_by_step_group_witness.reductions = {};' newline_text ...
    '    end' newline_text ...
    '    volume = rP*qP*sC*pC;' newline_text ...
    '    i_volume = find(diag(volume));' newline_text ...
    '    singular_values = svd(full(volume(i_volume,i_volume)));' newline_text ...
    '    factor_logdet = [spm_logdet(rP),spm_logdet(qP),spm_logdet(sC),spm_logdet(pC)];' newline_text ...
    '    stable_logdet = sum(factor_logdet);' newline_text ...
    '    energy = [qE''*qP*qE, rE''*rP*rE, pE''*pP*pE, sE''*sC*sE];' newline_text ...
    '    energy_delta = energy(1) + energy(2) - energy(3) - energy(4);' newline_text ...
    '    reduction = struct(''U'',full(U),''qE'',full(qE),''qC'',full(qC),' newline_text ...
    '        ''pE'',full(pE),''pC'',full(pC_projected),''rE'',full(rE),''rC'',full(rC),' newline_text ...
    '        ''qP'',full(qP),''pP'',full(pP),''rP'',full(rP),''sP'',full(sP),' newline_text ...
    '        ''sE'',full(sE),''sC'',full(sC),''precision_prior_inverse'',full(pC),' newline_text ...
    '        ''volume'',full(volume),''singular_values'',singular_values,' newline_text ...
    '        ''volume_condition'',max(singular_values)/min(singular_values),' newline_text ...
    '        ''log_determinant'',spm_logdet(volume),''energy_terms'',energy,''F'',F,' newline_text ...
    '        ''factor_log_determinants'',factor_logdet,''stable_log_determinant'',stable_logdet,' newline_text ...
    '        ''stable_F'',(stable_logdet - energy_delta)/2);' newline_text ...
    '    step_by_step_group_witness.reductions{end+1} = reduction;' newline_text ...
    'end']);
write_source(scratch, 'spm_log_evidence_reduce', s);
end

function text = source_text(root, name)
text = fileread(fullfile(root, [name '.m']));
text = strrep(text, sprintf('\r\n'), sprintf('\n'));
end

function text = replace_once(text, old, new)
index = strfind(text, old);
assert(numel(index) == 1, 'Expected a single instrumentation anchor: %s', old);
text = [text(1:index-1), new, text(index+length(old):end)];
end

function text = replace_section(text, first, following, replacement)
start = strfind(text, first);
stop = strfind(text, following);
assert(isscalar(start) && isscalar(stop) && start < stop, ...
    'Unexpected numerical-source layout near %s', first);
text = [text(1:start-1), replacement, text(stop:end)];
end

function write_source(root, name, text)
file = fopen(fullfile(root, [name '.m']), 'w');
assert(file ~= -1, 'Could not create private runtime adapter for %s', name);
cleanup = onCleanup(@() fclose(file)); %#ok<NASGU>
fwrite(file, text);
end

function close_scratch(scratch, original_directory, original_path, old_cmdline)
spm_get_defaults('cmdline', old_cmdline);
clear global step_by_step_group_witness
cd(original_directory);
path(original_path);
rmdir(scratch, 's');
end
