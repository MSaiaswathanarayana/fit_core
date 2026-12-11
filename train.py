import pandas as pd, numpy as np, json, joblib, re
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
D='data/raw/'
# ---------- 1. Food: K-means nutrient profiles + nearest-neighbour similarity
f=pd.read_csv(D+'Indian_Food_Nutrition_Processed.csv')
nut=list(f.columns[1:])
X=f[nut].fillna(f[nut].median())
Xs=StandardScaler().fit_transform(X)
km=KMeans(n_clusters=6,n_init=20,random_state=42).fit(Xs)
f['cluster']=km.labels_
short=['kcal','carb','protein','fat','sugar','fibre','sodium','calcium','iron','vitC','folate']
names={}
for c in range(6):
    z=pd.Series(km.cluster_centers_[c],index=short).sort_values(ascending=False)
    names[c]=f"{z.index[0].capitalize()}-dense" if z.iloc[0]>0.5 else "Balanced / light"
sim=cosine_similarity(Xs); np.fill_diagonal(sim,-1)
nb_food=[[int(j) for j in np.argsort(-sim[i])[:3]] for i in range(len(f))]
foods=[{"n":f.loc[i,'Dish Name'],"k":names[f.loc[i,'cluster']],"v":[round(float(x),2) for x in X.iloc[i]],"s":nb_food[i]} for i in range(len(f))]
# ---------- 2. Exercises: TF-IDF content similarity + merged difficulty
e=pd.read_csv(D+'exercises.csv')
fin=pd.read_csv(D+'final_exercise_dataset.csv')
diff=dict(zip(fin['name'].str.lower().str.strip(),fin['difficulty']))
sec=[c for c in e.columns if c.startswith('secondaryMuscles/')]
ins=[c for c in e.columns if c.startswith('instructions/')]
e['secT']=e[sec].fillna('').agg(' '.join,axis=1)
text=(e['target']+' '+e['bodyPart']+' '+e['equipment'].str.replace(' ','_')+' '+e['secT'])
tf=TfidfVectorizer(token_pattern=r'[a-zA-Z_]+').fit_transform(text)
esim=cosine_similarity(tf); np.fill_diagonal(esim,-1)
exs=[]
for i,r in e.reset_index(drop=True).iterrows():
    steps=[str(r[c])[:220] for c in ins if isinstance(r[c],str)][:3]
    nb=[int(j) for j in np.argsort(-esim[i])[:15]]
    d=diff.get(str(r['name']).lower().strip())
    exs.append({"n":r['name'],"b":r['bodyPart'],"e":r['equipment'],"t":r['target'],
                "s":[],
                "d":d if isinstance(d,str) else "","i":steps,"nb":nb})
for i,r in e.reset_index(drop=True).iterrows():
    exs[i]["s"]=[str(r[c]) for c in sec if isinstance(r[c],str)]
# ---------- 3. Activity classifier on UCI HAR (phone sensors)
tr=pd.read_csv(D+'train.csv'); te=pd.read_csv(D+'test.csv')
Xtr=tr.drop(columns=['subject','Activity']); Xte=te.drop(columns=['subject','Activity'])
clf=RandomForestClassifier(n_estimators=150,max_depth=25,n_jobs=-1,random_state=42).fit(Xtr,tr['Activity'])
acc=float((clf.predict(Xte)==te['Activity']).mean())
joblib.dump(clf,'models/har_activity_rf.joblib',compress=3)
from sklearn.metrics import classification_report
rep=classification_report(te['Activity'],clf.predict(Xte),output_dict=True)
json.dump({"test_accuracy":round(acc,4),"per_class_f1":{k:round(v['f1-score'],3) for k,v in rep.items() if isinstance(v,dict) and k in clf.classes_}},open('models/har_metrics.json','w'),indent=2)
# ---------- export for app
json.dump(foods,open('data/processed/foods.json','w'),ensure_ascii=False,separators=(',',':'))
json.dump(exs,open('data/processed/exercises.json','w'),ensure_ascii=False,separators=(',',':'))
json.dump({"food_clusters":names,"food_inertia":float(km.inertia_),"exercises":len(exs),"foods":len(foods),"har_test_accuracy":acc},open('models/training_summary.json','w'),indent=2)
print(json.dumps({"clusters":names,"har_acc":acc,"n_ex":len(exs),"n_food":len(foods)},indent=1))
print(e['equipment'].unique()[:20])
