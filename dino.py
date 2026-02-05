import torch

with open("dinos.txt", "r") as f:
    words = f.read().lower().splitlines()

chars = ['.'] + sorted(list(set(''.join(words))))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
vocab_size = len(chars)

N = torch.zeros((vocab_size, vocab_size), dtype=torch.int32)

for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        N[stoi[ch1], stoi[ch2]] += 1

P = (N + 1).float()
P /= P.sum(dim=1, keepdim=True)
print("***********Dinosaur Names ")

g = torch.Generator().manual_seed(42)

for _ in range(10):
    name = []
    ix = 0 
    while True:
        probs = P[ix]
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        if ix == 0:
            break
        name.append(itos[ix])
    print("".join(name))

log_likelihood = 0.0
n = 0

for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        log_likelihood += torch.log(P[ix1, ix2])
        n += 1

nll = -log_likelihood / n
print("\n***********Evaluation")
print(f"Cross Entropy: {nll:.4f}")

# Results:
# ***********Dinosaur Names 
# anusurovtis
# mabiaus
# ximusan
# silatongausashos
# man
# epichusas
# leszusangos
# boryrus
# dopa
# mnqhuyjiaucvehiaer

# ***********Evaluation
# Cross Entropy: 2.1445