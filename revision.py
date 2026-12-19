"""Révision P1/P2 : choix exclusivement DS1, test final explicite.

python revision.py --phase p1   # audit + candidats
python revision.py --phase blocks
python revision.py --phase p2
python revision.py --phase final  # après gel des choix ; DS2 a déjà été consulté historiquement
"""
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

from src.data_loader import DS1, DS2, patient_id
from src.evaluate import cross_validate_ds1, evaluate_on_ds2, evaluate_subset, strict_mask, plot_confusions, plot_roc
from src.feature_audit import candidates, describe_ds1, feature_decision_table
from src.models import MODEL_NAMES, MODEL_LABELS, BASELINE_MODEL, feature_columns
from src.pipeline import FAMILIES, family_of, load_or_build
from src.reduction import make_reducer

GUARDS = ("precision","recall_S","recall_V","recall_F")


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2),encoding="utf-8")


def fingerprint(df, cols):
    return hashlib.sha256(pd.util.hash_pandas_object(df[["record","sample","label"]+list(cols)],index=False).values.tobytes()).hexdigest()


def choose(summary, reference, *, tolerance=.05):
    """Règle annoncée avant DS2 : préserver précision/recalls par type et F1 moyen des plis.
    Parmi les candidats admissibles, maximiser le F1 moyen (pas minimiser k à tout prix).
    Les écarts <= 0,01 de la meilleure moyenne sont départagés par dispersion puis dimension.
    """
    ref = reference.iloc[0]
    valid = summary[summary.f1_mean_folds >= ref.f1_mean_folds - tolerance].copy()
    for metric in GUARDS:
        valid = valid[valid[metric] >= ref[metric] - tolerance]
    if valid.empty:
        return None
    best = valid.f1_mean_folds.max()
    return valid[valid.f1_mean_folds >= best-.01].sort_values(["f1_std_folds","dimension","config"]).iloc[0]


class Study:
    def __init__(self, args):
        self.args=args; self.out=Path(args.output);self.out.mkdir(parents=True,exist_ok=True)
        self.models=MODEL_NAMES
        self.ds1=self.load("DS1")
        if set(self.ds1.record.astype(str)) != set(DS1):
            raise ValueError("DS1 incomplet.")
        self.cols=feature_columns(self.ds1)
        self.signature=fingerprint(self.ds1,self.cols)
        groups=self.ds1.record.map(patient_id).to_numpy()
        self.fold_assignment={}
        for i,(_,va) in enumerate(GroupKFold(n_splits=5).split(self.ds1,self.ds1.label,groups),1):
            self.fold_assignment.update({str(g):i for g in set(groups[va])})

    def load(self, split, **kw):
        return load_or_build(split,data_dir=self.args.data_dir,cache_dir=self.args.cache_dir,n_jobs=self.args.jobs,**kw)

    def cv(self, config, df, cols, folder, reducer=None, dimension=None, models=None, splitter="group", balance="weights"):
        models=models or self.models; folder.mkdir(parents=True,exist_ok=True)
        previous=folder/f"{config}_summary.csv"
        if self.args.resume and previous.exists() and (folder/f"{config}_folds.csv").exists() and (folder/f"{config}_patients.csv").exists():
            candidate=pd.read_csv(previous)
            folds=pd.read_csv(folder/f"{config}_folds.csv")
            if list(candidate.model)==list(models) and len(folds)==5*len(models):
                print(f"CV {config}: résultat complet repris",flush=True)
                res=candidate
            else:res=None
        else:res=None
        if res is None:
            print(f"CV {config}: {len(cols)} entrées / {models}",flush=True)
            res, _, folds, patients, selected = cross_validate_ds1(df,cols,models,balance=balance,verbose=False,reducer=reducer,splitter=splitter,return_details=True,fold_assignment=self.fold_assignment if splitter=="group" else None)
            for fn,table in (("folds",folds),("patients",patients),("selected",selected),("summary",res)):
                if not table.empty:
                    table.insert(0,"config",config);table.to_csv(folder/f"{config}_{fn}.csv",index=False)
            if not selected.empty:
                selected.groupby(["model","feature"]).selected.mean().reset_index().to_csv(folder/f"{config}_stabilite_selection.csv",index=False)
        res["dimension"]=dimension if dimension is not None else len(cols)
        res["delta_f1_vs_logreg"]=res.f1-res.loc[res.model==BASELINE_MODEL,"f1"].iloc[0] if BASELINE_MODEL in set(res.model) else np.nan
        return res

    def p1(self):
        folder=self.out/"p1"; describe_ds1(self.ds1,self.cols,folder)
        sets=candidates(self.cols); save_json(folder/"candidats.json",sets)
        rows=[]
        # Sélection du sous-ensemble avec la baseline ; comparaisons des cinq modèles
        # sur la référence et la configuration retenue (pas de choix à partir de DS2).
        for name,cols in sets.items():
            rows.append(self.cv(name,self.ds1,cols,folder,models=[BASELINE_MODEL]))
        table=pd.concat(rows,ignore_index=True);table.to_csv(folder/"comparaison_candidats.csv",index=False)
        winner=choose(table,table[table.config=="reference"])
        chosen=winner.config if winner is not None else "reference"
        cols=sets[chosen]
        res=[self.cv("reference_cinq",self.ds1,self.cols,folder),self.cv("retenu_cinq",self.ds1,cols,folder)] if chosen!="reference" else [self.cv("retenu_cinq",self.ds1,cols,folder)]
        pd.concat(res).to_csv(folder/"comparaison_modeles.csv",index=False)
        decision={"signature":self.signature,"name":chosen,"features":cols,"rule":"logreg; F1 moyen; garde-fous 0.05; tolérance 0.01"}
        save_json(folder/"choix.json",decision)
        feature_decision_table(self.cols,cols).to_csv(folder/"features_finales.csv",index=False)
        print("P1 gelé :",chosen,len(cols),flush=True)

    def read_choice(self, path):
        d=json.loads(path.read_text(encoding="utf-8"))
        if d["signature"]!=self.signature:raise ValueError("DS1 différent du jeu utilisé pour le choix.")
        return d

    def blocks(self):
        folder=self.out/"blocs"; rows=[]
        def run(name, kind, df, cols, **kw):
            res=self.cv(name,df,cols,folder,models=["logreg","xgb"],**kw)
            res["type"]=kind;rows.append(res);pd.concat(rows).to_csv(folder/"comparaison.csv",index=False)
        run("reference","reference",self.ds1,self.cols)
        for fam in FAMILIES:
            run("sans_"+fam,"ablation famille",self.ds1,[c for c in self.cols if family_of(c)!=fam])
            run("seul_"+fam,"famille isolée",self.ds1,[c for c in self.cols if family_of(c)==fam])
        run("validation_stratifiee","sensibilité protocole",self.ds1,self.cols,splitter="stratified")
        for name,p,s,lead in [
            ("sans_correction",{"baseline":"none"},{}, "MLII"),("sans_filtre",{"filter_method":"none"},{}, "MLII"),
            ("sans_norm",{"norm":"none"},{}, "MLII"),("sans_recalage",{},{"align":False}, "MLII"),
            ("passe_haut",{"baseline":"highpass"},{}, "MLII"),("minmax",{"norm":"minmax"},{}, "MLII"),
            ("fenetre_05",{},{"pre":.2,"post":.3}, "MLII"),("fenetre_09",{},{"pre":.35,"post":.55}, "MLII"),
            ("seconde",{},{},"second"),("deux_derivations",{},{},"both")]:
            df=self.load("DS1",preprocessing=p,segmentation=s,lead=lead)
            run(name,"ablation" if name.startswith("sans_") else "sensibilité",df,feature_columns(df))
        run("sans_pondération","sensibilité équilibre",self.ds1,self.cols,balance="none")
        run("smote","sensibilité équilibre",self.ds1,self.cols,balance="smote")

    def p2(self):
        choice=self.read_choice(self.out/"p1"/"choix.json"); cols=choice["features"];folder=self.out/"p2";folder.mkdir(exist_ok=True)
        X=self.ds1[cols].to_numpy(float)
        Z=StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
        pca=PCA().fit(Z)
        pd.DataFrame(np.cov(Z,rowvar=False),index=cols,columns=cols).to_csv(folder/"covariance.csv")
        pd.DataFrame(pca.components_.T,index=cols,columns=[f"PC{i+1}" for i in range(len(pca.components_))]).to_csv(folder/"loadings.csv")
        var=pd.DataFrame({"k":range(1,len(pca.components_)+1),"eigenvalue":pca.explained_variance_,"variance":pca.explained_variance_ratio_})
        var["cumulative"]=var.variance.cumsum();var.to_csv(folder/"variance.csv",index=False)
        ax=var.plot(x="k",y="cumulative",marker="o",legend=False);ax.set(ylabel="Variance cumulée",ylim=(0,1.05));ax.figure.savefig(folder/"variance.png",dpi=150);plt.close(ax.figure)
        ref=self.cv("reference",self.ds1,cols,folder,models=[BASELINE_MODEL])
        grid=sorted({k for k in [3,8,15,25,len(cols)-1] if 1<=k<len(cols)})
        configs={}; rows=[ref]
        for method in ("pca","anova","mi","rfe","rf"):
            for k in grid:
                name=f"{method}_{k}";configs[name]={"features":cols,"method":method,"k":k}
                rows.append(self.cv(name,self.ds1,cols,folder,make_reducer(method,k),k,[BASELINE_MODEL]))
                pd.concat(rows).to_csv(folder/"recherche_ds1.csv",index=False)
        phys=[c for c in candidates(cols)["rr_relatifs_qrs"]]
        if phys and len(phys)<len(cols):
            configs["physiologie"]={"features":phys,"method":None,"k":len(phys)}
            rows.append(self.cv("physiologie",self.ds1,phys,folder,models=[BASELINE_MODEL]))
        table=pd.concat(rows,ignore_index=True);table.to_csv(folder/"recherche_ds1.csv",index=False)
        final={"complet":{"features":cols,"method":None,"k":len(cols)}}
        for category,names in [("pca",[n for n in configs if n.startswith("pca_")]),("selection",[n for n in configs if n!="physiologie" and not n.startswith("pca_")])]:
            win=choose(table[table.config.isin(names)],ref)
            # Si aucune réduction admissible, la tester comme comparaison exploratoire, pas comme recommandation.
            if names:
                if win is None:
                    win=table[table.config.isin(names)].sort_values("f1_mean_folds",ascending=False).iloc[0]
                    admissible=False
                else: admissible=True
                final[category]={**configs[win.config],"admissible":admissible}
        if "physiologie" in configs:final["physiologie"]=configs["physiologie"]
        if "physiologie" not in final and phys: final["physiologie"]={"features":phys,"method":None,"k":len(phys)}
        allres=[]
        for name,c in final.items():
            red=make_reducer(c["method"],c["k"])
            allres.append(self.cv("final_"+name,self.ds1,c["features"],folder,red,c["k"]))
        pd.concat(allres).to_csv(folder/"comparaison_modeles.csv",index=False)
        save_json(folder/"choix.json",{"signature":self.signature,"configs":final})

    def final(self):
        p1=self.read_choice(self.out/"p1"/"choix.json")
        p2=self.read_choice(self.out/"p2"/"choix.json")
        if p2["configs"]["complet"]["features"] != p1["features"]:
            raise ValueError("Choix P2 incompatible avec le choix P1 ; recalculer P2.")
        # Ne charger DS2 qu'après les deux décisions figées.
        ds2=self.load("DS2")
        if set(ds2.record.astype(str))!=set(DS2):raise ValueError("DS2 incomplet.")
        folder=self.out/"test_final";folder.mkdir(exist_ok=True)
        configs=dict(p2["configs"])
        if p1["features"]!=self.cols:configs={"p1_reference":{"features":self.cols,"method":None,"k":len(self.cols)},**configs}
        save_json(folder/"configurations_figees.json",configs)
        rows=[]
        for name,c in configs.items():
            print("Test final",name,flush=True)
            test,preds,scores,_=evaluate_on_ds2(self.ds1,ds2,c["features"],self.models,reducer=make_reducer(c["method"],c["k"]))
            strict=evaluate_subset(ds2,preds,scores,strict_mask(ds2),self.models)
            for scope,r in [("DS2 historique",test),("DS2 strict",strict)]:
                r.insert(0,"config",name);r.insert(1,"split",scope);r["dimension"]=c["k"];r["delta_f1_vs_logreg"]=r.f1-r.loc[r.model==BASELINE_MODEL,"f1"].iloc[0];rows.append(r)
            pd.concat(rows,ignore_index=True).to_csv(folder/"metriques.csv",index=False)
            mask=strict_mask(ds2)
            for suffix,y,ps,ss in [("",ds2.label,preds,scores),("_strict",ds2.label[mask],{m:preds[m][mask] for m in self.models},{m:scores[m][mask] for m in self.models})]:
                for plot,fig in [("confusions",plot_confusions(ps,y,self.models,MODEL_LABELS)),("roc",plot_roc(ss,y,self.models,MODEL_LABELS))]:
                    fig.savefig(folder/f"{name}{suffix}_{plot}.png",dpi=150);plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["p1","blocks","p2","final"],required=True)
    p.add_argument("--data-dir",default="data/mitdb");p.add_argument("--cache-dir",default="outputs/cache")
    p.add_argument("--output",default="outputs/revision");p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--resume",action="store_true",help="reprendre les CV complètes du même environnement et du même DS1")
    args=p.parse_args(argv);study=Study(args)
    env={"plateforme":platform.platform(),"python":platform.python_version(),"versions":{m:version(m) for m in ["numpy","scipy","pandas","scikit-learn","xgboost","wfdb","PyWavelets"]},"signature_ds1":study.signature}
    path=study.out/"environnement.json"
    if args.resume and (not path.exists() or json.loads(path.read_text(encoding="utf-8"))!=env):
        p.error("--resume exige exactement le même environnement et DS1 ; choisir un dossier --output différent sinon.")
    save_json(path,env)
    getattr(study,args.phase)()


if __name__=="__main__":main()
