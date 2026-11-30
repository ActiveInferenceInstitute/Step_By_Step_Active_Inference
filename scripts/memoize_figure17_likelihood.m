function [likelihood, read_stats] = memoize_figure17_likelihood(literal, model, outcomes, responses)
% Optional cache confined to one original Figure 17 inversion.
% The fixed, fully observed outcomes drive the inference. The two sampled
% process states and sampled control actions are bookkeeping on this flat
% path. Stock code still consumes six state and two action uniforms per trial.

eligible = is_fixed_figure17(model, outcomes, responses);
values = containers.Map('KeyType', 'char', 'ValueType', 'double');
draw_count = 8 * numel(outcomes);
hits = 0;
misses = 0;
fallbacks = 0;
verified_draws = 0;
likelihood = @evaluate;
read_stats = @stats;

    function L = evaluate(position, settings, observed, choices)
        if ~eligible || ~isstruct(position) || ~isscalar(position) || ...
                ~isequal(fieldnames(position), fieldnames(model.pE)) || ...
                ~isequal(settings.mdp, model.mdp) || ~isequal(settings.pE, model.pE) || ...
                ~isequal(observed, outcomes) || ~isequal(choices, responses)
            fallbacks = fallbacks + 1;
            L = literal(position, settings, observed, choices);
            return
        end

        vector = full(spm_vec(position));
        if ~isa(vector, 'double') || ~isreal(vector) || ...
                numel(vector) ~= numel(fieldnames(position)) || ~all(isfinite(vector))
            fallbacks = fallbacks + 1;
            L = literal(position, settings, observed, choices);
            return
        end
        key = reshape(num2hex(vector).', 1, []);
        if isKey(values, key)
            rand(draw_count, 1);
            hits = hits + 1;
            L = values(key);
            return
        end

        misses = misses + 1;
        before = rng;
        rand(draw_count, 1);
        expected_after = rng;
        rng(before);
        L = literal(position, settings, observed, choices);
        if ~isequal(rng, expected_after)
            eligible = false;
            return
        end
        verified_draws = verified_draws + draw_count;
        if isa(L, 'double') && isreal(L) && isscalar(L) && isfinite(L)
            values(key) = L;
        end
    end

    function report = stats()
        report = struct('eligible', eligible, 'hits', hits, 'misses', misses, ...
            'fallbacks', fallbacks, 'unique_positions', values.Count, ...
            'uniforms_per_call', draw_count, 'verified_draws', verified_draws, ...
            'cached_draws_advanced', hits * draw_count);
    end
end

function eligible = is_fixed_figure17(model, outcomes, responses)
active = sort(fieldnames(model.pE));
mdp = model.mdp;
unsupported = {'MDP','mdp','dem','demi','DEM','U','O','VOX','factor','s','u','evaluate','BMR'};
eligible = ...
    (isequal(active, {'alpha'; 'rs'}) || isequal(active, {'alpha'; 'eta'; 'rs'})) && ...
    isscalar(mdp) && mdp.T == 3 && isequal(size(mdp.V), [2, 5, 2]) && ...
    numel(mdp.A) == 3 && numel(mdp.B) == 2 && ...
    isequal(size(mdp.B{1}), [2, 2]) && isequal(size(mdp.B{2}), [4, 4, 4]) && ...
    ~any(isfield(mdp, unsupported)) && ...
    iscell(outcomes) && iscell(responses) && ~isempty(outcomes) && ...
    numel(outcomes) == numel(responses) && ...
    all(cellfun(@(x) isequal(size(x), [3, 3]) && all(x(:) > 0), outcomes)) && ...
    all(cellfun(@(x) isequal(size(x), [2, 2]) && all(x(:) > 0), responses));
end
