"""Offline synthetic CPU check. These updates never enter the paper scores."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from scripts.train import ROOT, train, make_model, forecasts, set_seed
from scripts.evaluate_and_decompose import score, correction
from torch.utils.data import DataLoader


def main():
    set_seed(1)
    torch.set_num_threads(2)
    device = torch.device('cpu')
    n = 8
    rng = np.random.default_rng(1234)
    hops = np.abs(np.arange(n)[:, None]-np.arange(n)).astype(np.float32)
    arrays = dict(adj_mx=(hops==1).astype(np.float32), sh_mx=hops, sd_mx=hops,
                  lap_mx=rng.random((n,8),dtype=np.float32),
                  dtw_matrix=rng.random((n,n),dtype=np.float32),
                  pattern_keys=rng.standard_normal((16,3,1),dtype=np.float32))
    x = torch.cat((torch.rand(2,12,n,2),torch.nn.functional.one_hot(
        torch.randint(7,(2,12,n)),7).float()),-1)
    y = torch.rand(2,12,n,1)
    mask = torch.ones_like(y,dtype=torch.bool)
    mask[:,0,0] = False
    y[:,0,1] = -1  # observed physical zero with mean=std=1
    ds = [dict(X=x[i],y=y[i],y_mask=mask[i]) for i in range(2)]
    cfgs = [f'pdformer_eda/D6_30s_S1_E{i}' for i in range(6)] + [
        'stid/D6_30s_S1','graph_wavenet/D6_30s_S1']
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        for key,array in arrays.items():
            np.save(path/(key+'.npy'),array)
        for name in cfgs:
            cfg=json.loads((ROOT/'configs'/(name+'.json')).read_text())
            cfg.update(nodes=n, max_epochs=1, batch_size=2)
            if cfg['family']=='stid':
                cfg['model_args']['num_nodes']=n
            model,lap=make_model(cfg,path,path,device)
            out=path/name
            out.mkdir(parents=True)
            scaler=dict(train_mean=1.,train_std=1.)
            epoch,mae,history=train(model,cfg,dict(train=ds,valid=ds),np.array([[0,1]]),
                                    lap,device,scaler,out)
            pred,truth,ok=forecasts(model,DataLoader(ds,batch_size=2),lap,device,scaler)
            if (epoch!=0 or history[0]['optimizer_updates']!=1 or pred.shape!=tuple(y.shape)
                    or not np.isfinite(pred).all() or ok.sum()!=y.numel()-2 or (truth[ok]==0).sum()!=2):
                raise ValueError(name)
            np.testing.assert_allclose(score(pred-truth,ok)[0],mae,atol=2e-6)
            print('PASS',name)
    a=np.array([2.,0.,3.,99.])
    b=np.array([1.,1.,-1.,99.])
    target=np.zeros(4)
    valid=np.array([True,True,True,False])
    r=correction(a,b,target,valid)
    np.testing.assert_allclose([r['G'],r['A']-r['B']-r['C']],[2/3,2/3])
    print('PASS: synthetic fit, validation, restore, predictions, zero handling and decomposition.')


if __name__=='__main__':
    main()
