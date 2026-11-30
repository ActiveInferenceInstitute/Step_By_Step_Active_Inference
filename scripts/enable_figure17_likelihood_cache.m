function source = enable_figure17_likelihood_cache(source)
% Apply solely to the private recorder copy of the pinned author estimator.
fit = '[Ep,Cp,F] = spm_nlsi_Newton(M,DCM.U,DCM.Y);';
store = 'DCM.M   = M;';
assert(isscalar(strfind(source, fit)) && isscalar(strfind(source, store)), ...
    'Expected unique anchors in the publication-era estimator');
setup = sprintf(['source_likelihood = M.L;\n' ...
    '[M.L, cache_stats] = memoize_figure17_likelihood(M.L,M,DCM.U,DCM.Y);\n']);
record = sprintf(['DCM.step_by_step_likelihood_cache = cache_stats();\n' ...
    'M.L = source_likelihood;\n']);
source = strrep(source, fit, [setup fit]);
source = strrep(source, store, [record store]);
end
