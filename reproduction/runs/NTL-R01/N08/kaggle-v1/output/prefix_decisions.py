"""Decision rules for the two variants which use the selected rows' likelihood."""
import numpy as np

def fable_return(base, post, labels):
    f = labels.index("claude-fable-5")
    glm = [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]
    before = base[:, f] - base[:, glm].max(1)
    after = post[:, f] - post[:, glm].max(1)
    return (np.isin(base.argmax(1), glm) & (post.argmax(1) == f)
            & (after - before >= .30) & (after >= .25))

def sibling_agreement(base, post, refined, labels, style_winners):
    # The likelihood winner must also be the style head's top sibling.
    original, vote = base.argmax(1), post.argmax(1)
    family = np.asarray([s.split('-')[0] for s in labels])
    top = np.argsort(refined,axis=1)[:,-2:]
    runner, winner = top[:,0], top[:,1]
    row = np.arange(len(base))
    close = refined[row,winner] - refined[row,runner] <= np.log(2.)
    return ((original != vote) & (vote == runner) & (family[vote] == family[winner])
            & np.isin(family[vote], ['claude','gpt','gemini']) & close
            & (style_winners[row,vote] == vote))
