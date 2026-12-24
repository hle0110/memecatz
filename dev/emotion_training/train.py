"""Step 2: two larger teachers, then the small model that ships, trained on their
answers and the labels together, with its confidence corrected at the end."""
from net import *

X, Y = load("train")
V, W = load("public")
answers = []
for seed in (1, 2):
    torch.manual_seed(seed); np.random.seed(seed)
    answers.append(probs(train(Net((32, 64, 128, 224), 2, .4), X, Y, V, W, 40, f"teacher{seed}"), X))
torch.manual_seed(7); np.random.seed(7)
model = train(Net((16, 32, 64, 128), 2, .1), X, Y, V, W, 60, "small", lr=3e-3, soft=sum(answers) / 2, log=20)

# Sharpen the answers until average confidence equals how often they are right:
# the mood levels and the daily challenge's pass mark rely on it.
model.eval()
with torch.no_grad():
    a, b = [torch.cat([model(turn(center(v))) for v in V.split(512)]) for turn in (lambda x: x, lambda x: x.flip(3))]
both = lambda t: ((a * t).softmax(1) + (b * t).softmax(1)) / 2
t = min(np.arange(1, 3, .05), key=lambda t: abs(both(t).max(1)[0].mean().item() - both(t).argmax(1).eq(W).float().mean().item()))
state = {k: v.cpu() for k, v in model.state_dict().items()}
for k in ("f.weight", "f.bias"):
    state[k] = state[k] * float(t)
print(f"sharpened x{t:.2f}")

model.load_state_dict(state); model.eval()
x = center(V[:200])
with torch.no_grad():
    p = model(x).softmax(1).cpu().numpy()
np.savez(D + "final.npz", __ch=model.cfg[0], __depth=model.cfg[1], __x=x[:, 0].cpu().numpy(), __p=p,
         **{k: v.numpy() for k, v in state.items() if "num_batches" not in k})
