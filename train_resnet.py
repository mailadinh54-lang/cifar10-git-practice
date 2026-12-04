"""CIFAR-10 ResNet-9: stratified validation, train-only augmentation, final test."""
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parent

def choose_device():
    if torch.cuda.is_available(): return torch.device('cuda'), torch.cuda.get_device_name(0)
    try:
        import torch_directml as dml
        devices = [(i, dml.device_name(i).replace('\x00','')) for i in range(dml.device_count())]
        selected = next(((i,n) for i,n in devices if 'NVIDIA' in n), devices[0])
        return dml.device(selected[0]), selected[1] + ' (DirectML)'
    except (ImportError, IndexError, TypeError):
        return torch.device('cpu'), 'CPU'

class ResNet9(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        def block(a,b,pool=False):
            layers=[nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True)]
            if pool: layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)
        self.prep=block(3,width)
        self.layer1=block(width,width*2,True)
        self.res1=nn.Sequential(block(width*2,width*2),block(width*2,width*2))
        self.layer2=block(width*2,width*4,True)
        self.layer3=block(width*4,width*8,True)
        self.res2=nn.Sequential(block(width*8,width*8),block(width*8,width*8))
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(width*8,10))
    def forward(self,x):
        x=self.layer1(self.prep(x));x=x+self.res1(x)
        x=self.layer3(self.layer2(x));x=x+self.res2(x)
        return self.head(x)

MEAN=torch.tensor([0.4914,0.4822,0.4465]).view(1,3,1,1)
STD=torch.tensor([0.2470,0.2435,0.2616]).view(1,3,1,1)

def prepare(raw,augment=False):
    x=raw.permute(0,3,1,2).float()/255.
    if augment:
        padded=F.pad(x,(4,4,4,4),mode='reflect')
        shifts=torch.randint(0,9,(len(x),2)).tolist()
        x=torch.stack([padded[i,:,a:a+32,b:b+32] for i,(a,b) in enumerate(shifts)])
        flips=torch.rand(len(x))<0.5
        x[flips]=x[flips].flip(-1)
    return (x-MEAN)/STD

@torch.no_grad()
def evaluate(model,raw,labels,device,batch_size):
    model.eval();predictions=[];loss_sum=0.
    for start in range(0,len(labels),batch_size):
        end=start+batch_size
        logits=model(prepare(raw[start:end]).to(device)).cpu()
        loss_sum += F.cross_entropy(logits,labels[start:end],reduction='sum').item()
        predictions.append(logits.argmax(1))
    predictions=torch.cat(predictions)
    return float((predictions==labels).float().mean()*100),loss_sum/len(labels),predictions

def run(epochs=30,batch_size=128,width=32,smoke=False):
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(4)
    device,device_name=choose_device()
    print('DEVICE',device_name,flush=True)
    model=ResNet9(width).to(device)
    print('PARAMETERS',sum(p.numel() for p in model.parameters()),flush=True)
    if smoke:
        optim=torch.optim.SGD(model.parameters(),lr=.01,momentum=.9)
        start=time.time()
        for _ in range(6):
            x=torch.randn(batch_size,3,32,32).to(device);y=torch.randint(0,10,(batch_size,)).to(device)
            optim.zero_grad(set_to_none=True);loss=F.cross_entropy(model(x),y);loss.backward();optim.step()
            print('SMOKE',float(loss.detach().cpu()),flush=True)
        print('SECONDS_PER_STEP',(time.time()-start)/6,flush=True)
        return
    train=CIFAR10(str(ROOT/'data'),train=True,download=True)
    raw=torch.from_numpy(train.data);labels=torch.tensor(train.targets)
    # Fixed, disjoint stratified split; the official test set is not loaded yet.
    generator=torch.Generator().manual_seed(42);train_ids=[];val_ids=[]
    for c in range(10):
        ids=torch.where(labels==c)[0];ids=ids[torch.randperm(len(ids),generator=generator)]
        val_ids.append(ids[:500]);train_ids.append(ids[500:])
    train_ids=torch.cat(train_ids);val_ids=torch.cat(val_ids)
    assert len(set(train_ids.tolist()) & set(val_ids.tolist()))==0
    train_raw,train_labels=raw[train_ids],labels[train_ids]
    val_raw,val_labels=raw[val_ids],labels[val_ids]
    out=ROOT/'resnet_results';out.mkdir(exist_ok=True)
    np.savez(out/'split_indices.npz',train=train_ids.numpy(),validation=val_ids.numpy())
    optimizer=torch.optim.SGD(model.parameters(),lr=.12,momentum=.9,weight_decay=5e-4,nesterov=True)
    steps=math.ceil(len(train_ids)/batch_size)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.12,epochs=epochs,steps_per_epoch=steps,pct_start=.15,div_factor=12,final_div_factor=100)
    best=-1.;history=[];start=time.time()
    for epoch in range(1,epochs+1):
        model.train();order=torch.randperm(len(train_ids));loss_sum=0.;correct=0
        for step,offset in enumerate(range(0,len(order),batch_size)):
            ids=order[offset:offset+batch_size]
            x=prepare(train_raw[ids],True).to(device);y=train_labels[ids].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(x);loss=F.cross_entropy(logits,y)
            loss.backward();optimizer.step();scheduler.step()
            loss_sum+=float(loss.detach().cpu())*len(ids)
            correct+=(logits.detach().cpu().argmax(1)==train_labels[ids]).sum().item()
            if step%100==0: print(f'EPOCH {epoch}/{epochs} STEP {step}/{steps}',flush=True)
        acc,val_loss,_=evaluate(model,val_raw,val_labels,device,batch_size)
        row={'epoch':epoch,'train_loss':loss_sum/len(train_ids),'train_accuracy':100*correct/len(train_ids),'validation_loss':val_loss,'validation_accuracy':acc,'lr':scheduler.get_last_lr()[0],'elapsed_seconds':round(time.time()-start,1)}
        history.append(row)
        if acc>best:
            best=acc;best_epoch=epoch
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},out/'best_resnet9.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        print(json.dumps(row),flush=True)
    model.load_state_dict(torch.load(out/'best_resnet9.pt',map_location='cpu',weights_only=True))
    # Evaluate the selected model on the official test set once.
    test=CIFAR10(str(ROOT/'data'),train=False,download=True)
    test_raw=torch.from_numpy(test.data);test_labels=torch.tensor(test.targets)
    test_acc,test_loss,pred=evaluate(model,test_raw,test_labels,device,batch_size)
    matrix=torch.zeros(10,10,dtype=torch.int64)
    for t,p in zip(test_labels,pred):matrix[t,p]+=1
    wrong=torch.where(test_labels!=pred)[0][:8].tolist()
    results={'model':'ResNet-9','width':width,'parameters':sum(p.numel() for p in model.parameters()),'seed':42,'epochs':epochs,'batch_size':batch_size,'training_size':45000,'validation_size':5000,'best_epoch':best_epoch,'best_validation_accuracy':best,'test_accuracy':test_acc,'test_correct':int((pred==test_labels).sum()),'test_total':10000,'test_loss':test_loss,'baseline_test_accuracy':55.53,'improvement_percentage_points':test_acc-55.53,'device':device_name,'elapsed_seconds':round(time.time()-start,1),'classes':test.classes,'confusion_matrix':matrix.tolist(),'wrong_examples':[{'index':i,'true':test.classes[test_labels[i]],'predicted':test.classes[pred[i]]} for i in wrong],'pretrained':False}
    (out/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('FINAL_RESULTS',json.dumps(results),flush=True)
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=30);parser.add_argument('--batch-size',type=int,default=128);parser.add_argument('--width',type=int,default=32);parser.add_argument('--smoke',action='store_true');a=parser.parse_args()
    run(a.epochs,a.batch_size,a.width,a.smoke)
