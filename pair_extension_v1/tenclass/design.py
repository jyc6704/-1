"""T0 design with deterministic exposure orders through 32 epochs."""
from experiment_data import np, split_sources, stable_seed, assign_colors, validate_colors, palette, digest, save_npz, write_json

def shared_design(root, name, source, seed, epochs, p_values):
    folder = root/'shared'/name/f'seed{seed}'
    pi = np.random.default_rng(stable_seed(seed,'permutation')).permutation(10)
    splits = split_sources(source['ids'],source['labels'],stable_seed(name,seed,'split'))
    hue = np.random.default_rng(stable_seed(name,seed,'train_hue')).uniform(-5,5,len(source['labels'])).astype(np.float32)
    thue = np.random.default_rng(stable_seed(name,seed,'test_hue')).uniform(-5,5,len(source['test_labels'])).astype(np.float32)
    arrays = {**splits,'permutation':pi,'hue':hue,'test_hue':thue,'test_ids':source['test_ids']}
    frequency = {}
    for p in p_values:
        key=f'exposure_p{round(p*100):03d}'
        a=assign_colors(source['labels'][splits['exposure']],p,pi,stable_seed(name,seed,'exposure_colors'))
        arrays[key]=a
        frequency[key]=validate_colors(source['labels'][splits['exposure']],a,p,pi)
    for e in range(1,epochs+1):
        key=f'recovery_colors_{e}'
        a=assign_colors(source['labels'][splits['recovery']],.1,pi,stable_seed(name,seed,'recovery_colors',e))
        arrays[key]=a
        frequency[key]=validate_colors(source['labels'][splits['recovery']],a,.1,pi)
    for phase,count in [('exposure',32),('recovery',epochs)]:
        for e in range(1,count+1):
            arrays[f'{phase}_order_{e}']=np.random.default_rng(stable_seed(name,seed,phase,'order',e)).permutation(len(splits[phase]))
    path=folder/'design.npz'
    if path.exists():
        with np.load(path) as old:
            if set(old.files)!=set(arrays) or any(not np.array_equal(old[k],a) for k,a in arrays.items()):
                raise ValueError('Shared design changed; choose a new output folder.')
    else:
        save_npz(path,**arrays)
    write_json(folder/'color_counts.json',frequency)
    write_json(folder/'manifest.json',{'dataset':name,'seed':seed,'design_sha256':digest(path),
               'permutation':pi.tolist(),'counts':{k:len(v) for k,v in splits.items()},
               'seed_scheme':'SHA256 of JSON tuple(dataset, seed, stage, purpose, epoch)',
               'exposure_epochs':32,'recovery_epochs':epochs})
    return {**arrays,'palette':palette(hue),'test_palette':palette(thue),'hash':digest(path)}
