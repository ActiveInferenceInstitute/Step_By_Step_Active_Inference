function run_spm_figure17_reference(author, spm_root, out_dir, seed, branch, varargin)
% Execute the original Figure 17 Sim=4 or Sim=5 numerical driver sections.
% Source and output arguments are absolute paths. Published arithmetic,
% model options and loop order are retained. Graphics are skipped.
% Branches demo and cohorts keep the source RNG order. For parallel compatible
% reruns, participant takes (number of fitted parameters, participant index).
% A trailing 'memoized' opts one participant into exact-position caching while
% keeping each likelihood call's stock nuisance RNG transition.
% controlled-cohorts takes the directory containing those 12 case directories.
original_path = path;
original_directory = pwd;
scratch = tempname();
mkdir(scratch);
cleanup = onCleanup(@() restore(scratch, original_path, original_directory)); %#ok<NASGU>
addpath(spm_root, fullfile(spm_root,'toolbox','DEM'));
addpath(author, '-begin');
addpath(scratch, '-begin');
cd(scratch);
memoize = strcmp(branch,'participant') && numel(varargin) == 3;
if memoize
    assert(strcmp(varargin{3},'memoized'),'The optional participant adapter is memoized');
end
install_figure17_recorders(author, spm_root, scratch, memoize);

metadata = struct('schema',1, 'runtime',version, 'architecture',computer, ...
    'author_revision','20a3c06456dec925a6b2f4bcdf3b1639ed5cfafb', ...
    'spm_revision','3085dac00ac804adb190a7e82c6ef11866c8af02', ...
    'seed',seed, 'rng','twister', 'index_base',1, 'branch',branch);
if exist('OCTAVE_VERSION','builtin')
    metadata.engine = 'GNU Octave';
    metadata.constructor = 'Published constructor with explicit separators in four matrix expressions';
else
    metadata.engine = 'MATLAB';
    metadata.constructor = 'Verbatim published constructor';
end
[metadata.spm,metadata.spm_release] = spm('Ver','',1);
assert(strcmp(metadata.spm_release,'7771'));
metadata.adapters = 'Omit graphics and record the stock Newton updates without changing inference';
metadata.stream_layout = 'source_continuous';
metadata.likelihood_adapter = 'literal_source';
if memoize
    metadata.likelihood_adapter = 'memoized_duplicate_positions_verified_rng';
end
author_source = source_lines(fullfile(author,'Step_by_Step_AI_Guide.m'));
if ~exist(out_dir,'dir'), mkdir(out_dir); end
mdp = constructor(author_source);
rng(seed,'twister');
switch branch
    case 'demo'
        run_demo(author_source,mdp,out_dir,metadata);
    case 'cohorts'
        run_cohorts(author_source,mdp,out_dir,metadata);
    case 'participant'
        assert(any(numel(varargin) == [2,3]),'participant requires parameter count and participant index');
        run_participant(author_source,mdp,out_dir,metadata,varargin{1:2});
    case 'controlled-cohorts'
        assert(numel(varargin) == 1,'controlled-cohorts requires the case directory');
        run_controlled_cohorts(author_source,out_dir,metadata,varargin{1});
    otherwise
        error('Expected demo, cohorts, participant, or controlled-cohorts.');
end
end

function mdp = constructor(lines)
rs1 = 4;
Sim = 1; %#ok<NASGU>
statement = join_lines(lines(65:631));
if exist('OCTAVE_VERSION','builtin')
    pairs = {'pHA 1-pHA','pHA, (1-pHA)'; '1-pHA pHA','(1-pHA), pHA'; ...
        'pWin 1-pWin','pWin, (1-pWin)'; '1-pWin pWin','(1-pWin), pWin'};
    for index = 1:size(pairs,1)
        statement = strrep(statement,pairs{index,1},pairs{index,2});
    end
end
eval(statement);
end

function run_demo(lines,mdp,out_dir,metadata)
eval(join_lines(lines(716:760)));
[MDP,generation] = captured_solve(MDP);
save(fullfile(out_dir,'figure17-demo-generated.mat'),'generation','metadata','-v7');
eval(join_lines(lines(780:803)));
eval(join_lines(lines(817:829)));
fit = observed_fit(DCM);
fit.prior_natural = prior;
fit.posterior_natural = posterior;
truth = [alpha,rs,MDP(1).eta];
demo = struct('truth',truth, 'generated',generation,'fit',fit);
save(fullfile(out_dir,'figure17-demo.mat'),'demo','metadata','-v7');
end

function run_cohorts(lines,mdp,out_dir,metadata)
eval(join_lines(lines(861:900)));
two = {};
three = {};
eval(cohort_driver(lines,2,[]));
eval(cohort_driver(lines,3,[]));
write_cohorts(lines,out_dir,metadata,two,three);
end

function run_participant(lines,mdp,out_dir,metadata,parameters,identity)
assert(any(parameters == [2,3]) && isscalar(parameters),'Use 2 or 3 fitted parameters');
assert(isscalar(identity) && any(identity == (1:6)),'Use a participant index from 1 to 6');
metadata.stream_layout = 'independent_participant_streams';
metadata.participant_seed = metadata.seed + 1000*parameters + identity;
metadata.parameters = parameters;
metadata.participant_index = identity;
rng(metadata.participant_seed,'twister');
eval(join_lines(lines(861:900)));
target_alpha = alpha_sequence(mod(identity-1,numel(alpha_sequence))+1); %#ok<NASGU>
target_rs = rs_sequence(floor((identity-1)/numel(alpha_sequence))+1); %#ok<NASGU>
two = {};
three = {};
eval(cohort_driver(lines,parameters,identity));
assert(numel(two) + numel(three) == 1);
end

function text = cohort_driver(lines,parameters,identity)
if parameters == 2
    start_line = 901;
    source = lines(start_line:1026);
    source{922-start_line+1} = '[MDP_temp,generation] = captured_solve(MDP_temp);';
    source{924-start_line+1} = '';
    source{925-start_line+1} = checkpoint_expression('generated','two');
    source{980-start_line+1} = '[MDP_best,postfit] = captured_solve(MDP_best);';
    source{1014-start_line+1} = checkpoint_expression('complete','two');
else
    start_line = 1030;
    source = lines(start_line:1176);
    source{1058-start_line+1} = '[MDP_temp,generation] = captured_solve(MDP_temp);';
    source{1060-start_line+1} = '';
    source{1061-start_line+1} = checkpoint_expression('generated','three');
    source{1126-start_line+1} = '[MDP_best,postfit] = captured_solve(MDP_best);';
    source{1160-start_line+1} = checkpoint_expression('complete','three');
end
if ~isempty(identity)
    source{3} = 'if rs ~= target_rs || alpha ~= target_alpha, continue; end';
end
text = join_lines(source);
end

function run_controlled_cohorts(lines,out_dir,metadata,case_dir)
metadata.stream_layout = 'independent_participant_streams';
metadata.group_seed = metadata.seed + 4000;
metadata.likelihood_adapter = 'per_participant';
metadata.participant_likelihood_adapters = cell(2,6);
results = cell(2,6);
participant_metadata = cell(2,6);
cohort_names = {'two','three'};
for parameters = 2:3
    for identity = 1:6
        case_path = fullfile(case_dir,sprintf('gen%d-%02d',parameters,identity), ...
            sprintf('figure17-%s-1.mat',cohort_names{parameters-1}));
        record = load(case_path,'participant','metadata');
        origin = record.metadata;
        assert(strcmp(origin.stream_layout,metadata.stream_layout) && ...
            strcmp(origin.architecture,metadata.architecture) && ...
            strcmp(origin.runtime,metadata.runtime) && strcmp(origin.engine,metadata.engine) && ...
            strcmp(origin.spm_revision,metadata.spm_revision) && ...
            strcmp(origin.author_revision,metadata.author_revision) && ...
            origin.seed == metadata.seed && origin.parameters == parameters && ...
            origin.participant_index == identity && ...
            origin.participant_seed == metadata.seed + 1000*parameters + identity, ...
            'Unexpected seed or source stamp on %s',case_path);
        results{parameters-1,identity} = record.participant;
        participant_metadata{parameters-1,identity} = origin;
        if isfield(origin,'likelihood_adapter')
            metadata.participant_likelihood_adapters{parameters-1,identity} = origin.likelihood_adapter;
        else
            metadata.participant_likelihood_adapters{parameters-1,identity} = 'literal_source';
        end
    end
end
rng(metadata.group_seed,'twister');
write_cohorts(lines,out_dir,metadata,results(1,:),results(2,:),participant_metadata);
end

function write_cohorts(lines,out_dir,metadata,two,three,participant_metadata)
F_2_params = cellfun(@(case_record) case_record.evidence,two);
F_3_params = cellfun(@(case_record) case_record.evidence,three);
eval(join_lines(lines(1181:1184)));
bms = struct('log_evidence',[F_2_params F_3_params], 'alpha',alpha, ...
    'expected_frequency',exp_r,'exceedance',xp,'protected_exceedance',pxp,'omnibus_risk',bor);
recovery = {recoverability(two,2),recoverability(three,3)};
cohorts = struct('two',{two},'three',{three},'bms',bms,'recovery',{recovery}, ...
    'group_rng_before',rng);
if nargin == 6
    cohorts.participant_metadata = participant_metadata;
end
save(fullfile(out_dir,'figure17-cohorts.mat'),'cohorts','metadata','-v7');
end

function statement = checkpoint_expression(phase, cohort)
if strcmp(phase,'generated')
    statement = sprintf(['identity = numel(%s) + 1; ' ...
        'name = fullfile(out_dir,sprintf(''figure17-%s-%%d-generated.mat'',identity)); ' ...
        'save(name,''generation'',''metadata'',''-v7'');'],cohort,cohort);
    return
end
if strcmp(cohort, 'two')
    suffix = '2';
else
    suffix = '3';
end
statement = sprintf(['participant = observed_fit(DCM); ' ...
    'participant.generated = generation; participant.postfit = postfit; ' ...
    'participant.truth = [alpha,rs,MDP_temp(1).eta]; ' ...
    'participant.prior_natural = DCM.prior; participant.posterior_natural = DCM.posterior; ' ...
    'participant.replay_parameters = [MDP_best(1).alpha,DCM.posterior(2),MDP_best(1).eta]; ' ...
    'participant.mean_log_likelihood = avg_LL_%s; ' ...
    'participant.mean_action_probability = avg_prob_%s; ' ...
    '%s{end+1} = participant; ' ...
    'name = fullfile(out_dir,sprintf(''figure17-%s-%%d.mat'',numel(%s))); ' ...
    'save(name,''participant'',''metadata'',''-v7''); clear DCM'], ...
    suffix,suffix,cohort,cohort,cohort);
end

function result = recoverability(participants,parameters)
truth = cellfun(@(participant) participant.truth,participants,'UniformOutput',false);
truth = vertcat(truth{:});
truth = truth(:,1:parameters);
estimates = cellfun(@(participant) participant.posterior_natural,participants,'UniformOutput',false);
estimates = vertcat(estimates{:});
log_likelihood = cellfun(@(participant) participant.mean_log_likelihood,participants);
mean_probabilities = cellfun(@(participant) participant.mean_action_probability,participants);
correlations = zeros(1,parameters);
significance = zeros(1,parameters);
for index = 1:parameters
    [r,p] = corrcoef([truth(:,index),estimates(:,index)]);
    correlations(index) = r(1,2);
    significance(index) = p(1,2);
end
result = struct('truth',truth,'estimates',estimates,'correlation',correlations, ...
    'significance',significance,'mean_log_likelihood',log_likelihood(:), ...
    'mean_action_probability',mean_probabilities(:));
end

function fit = observed_fit(DCM)
global step_by_step_fig17_newton
fit = struct('posterior',DCM.Ep,'covariance',full(DCM.Cp),'evidence',DCM.F, ...
    'prior',DCM.M.pE,'prior_covariance',full(DCM.M.pC), ...
    'parameter_names',{DCM.field},'trajectory',{step_by_step_fig17_newton});
if isfield(DCM,'step_by_step_likelihood_cache')
    fit.likelihood_cache = DCM.step_by_step_likelihood_cache;
end
end

function [MDP,result] = captured_solve(input)
% All random draws made on these flat paths are scalar uniforms.
% Read a speculative tape, then restore the RNG before stock inference.
before = rng;
values = rand(16384,1);
rng(before);
MDP = spm_MDP_VB_X_tutorial(input);
after = rng;
sentinel = rand();
rng(after);
stop = find(sentinel == values);
assert(isscalar(stop),'Reference sampler consumed more than the tape limit or had a sentinel collision');
decisions = size(MDP(1).u,2);
trials = numel(MDP);
probabilities = zeros(size(MDP(1).P,2),decisions,trials);
scored = zeros(decisions,trials);
for index = 1:trials
    probabilities(:,:,index) = reshape(MDP(index).P,[],decisions);
    for decision = 1:decisions
        scored(decision,index) = probabilities(MDP(index).u(2,decision),decision,index);
    end
end
result = struct('observations',cat(3,MDP.o),'actions',cat(3,MDP.u),'states',cat(3,MDP.s), ...
    'probabilities',probabilities,'scored_probabilities',scored,'draws',values(1:stop-1), ...
    'rng_before',before,'rng_after',after,'action_log_likelihood',sum(log(scored(:)+eps)));
end

function install_figure17_recorders(author,spm_root,scratch,memoize)
estimation = fileread(fullfile(author,'Estimate_parameters.m'));
estimation = replace_once(estimation,'[Ep,Cp,F] = spm_nlsi_Newton', ...
    sprintf(['global step_by_step_fig17_newton\nstep_by_step_fig17_newton = {};\n' ...
    'M.nograph = true;\n[Ep,Cp,F] = spm_nlsi_Newton']));
if memoize
    estimation = enable_figure17_likelihood_cache(estimation);
end
write_file(fullfile(scratch,'Estimate_parameters.m'),estimation);
newton = fileread(fullfile(spm_root,'spm_nlsi_Newton.m'));
newton = replace_once(newton,'G(k)  = F;',sprintf(['G(k)  = F;\n' ...
    'global step_by_step_fig17_newton\n' ...
    'step_by_step_fig17_newton{end+1} = struct(''iteration'',k,' ...
    '''position'',full(spm_vec(Ep)),''evidence'',F,''log_likelihood'',f,' ...
    '''covariance'',full(V*Cp*V''),''accepted'',double(F > C.F || k < 8));']));
write_file(fullfile(scratch,'spm_nlsi_Newton.m'),newton);
end

function parts = source_lines(file)
parts = regexp(fileread(file),'\r?\n','split');
end

function text = join_lines(parts)
linefeed = sprintf('\n');
text = [strjoin(parts,linefeed),linefeed];
end

function text = replace_once(text,old,new)
found = strfind(text,old);
assert(isscalar(found),'Missing or repeated instrumentation anchor: %s',old);
text = [text(1:found-1),new,text(found+numel(old):end)];
end

function write_file(name,text)
fid = fopen(name,'w');
assert(fid ~= -1,'Could not write private figure adapter.');
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fwrite(fid,text);
end

function restore(scratch,original_path,original_directory)
clear global step_by_step_fig17_newton
cd(original_directory);
path(original_path);
rmdir(scratch,'s');
end
