"""CI-only synthetic model exercise."""
from fxiii.research_boost import compare

if __name__=="__main__":
    grid=dict(signal=list("abcd"),policy=list("xyz"),regime=list("123"),stop=list(range(10)))
    rows={i:dict(reward=float(i%4==1)) for i in range(200)}
    result=compare(grid,rows,list(range(200,360)),42)
    assert result["predicted"][0]["id"]%4==1
    assert len(result["disputed"])==64

    from fxiii.meta_models import Trees
    data={i:[(j*3600,dict(regime=j%2,side=i),float((i+j)%2*2-1)) for j in range(50)]
          for i in range(3)}
    trees=Trees()
    assert trees.fit(data,17)
    pred=trees.predict({i:rows[0][1] for i,rows in data.items()})
    assert set(pred)==set(data) and all(0<=v["risk"]<=1 for v in pred.values())

    from tests_activity_smoke import smoke
    smoke()
    from tests_joint_smoke import smoke as joint_smoke
    joint_smoke()
