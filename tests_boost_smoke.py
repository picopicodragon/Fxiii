"""CI-only synthetic model exercise."""
from fxiii.research_boost import compare

if __name__=="__main__":
    grid=dict(signal=list("abcd"),policy=list("xyz"),regime=list("123"),stop=list(range(10)))
    rows={i:dict(reward=float(i%4==1)) for i in range(200)}
    result=compare(grid,rows,list(range(200,360)),42)
    assert result["predicted"][0]["id"]%4==1
    assert len(result["disputed"])==64
