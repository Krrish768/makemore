# Importing necessary libraries
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F

# Loading dataset
words = open("names.txt", "r").read().splitlines()

"""PART - 1 : USING NORMAL COUNTING OF CONSEQUTIVE LETTERS TO PREDICT THE NEXT LETTER"""

## Making count table N for every pair
N = torch.zeros((27, 27), dtype = torch.int32)
chars = sorted(list(set("".join(words))))
stoi = {s:i+1 for i, s in enumerate(chars)}
stoi["."] = 0

print(len(words))

for w in words:
  chs = ["."] + list(w) + ["."]
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    N[ix1, ix2] += 1

itos = {i:s for s,i in stoi.items()}

## Plotting graph/ Table of N for count of all pairs
plt.figure(figsize = (20, 20))
plt.imshow(N, cmap = "Blues")
for i in range(27):
  for j in range(27):
    chstr = itos[i] + itos[j]
    plt.text(j, i, chstr, ha="center", va = "bottom", color= "grey")
    plt.text(j, i, N[i,j].item(), ha="center", va = "top", color= "grey")
plt.axis("off")
plt.tight_layout()
plt.show()

## Mkaing 2D tensor with smoothed probability of N
P = (N+1).float()
P /= P.sum(1, keepdim = True)

## Making new words using P
g = torch.Generator().manual_seed(214748364)
for i in range(10):
  out = []
  ix = 0
  while True:
    p = P[ix]
    ix = torch.multinomial(p, num_samples = 1, replacement = True, generator = g).item()
    out.append(itos[ix])
    if ix == 0:
      break
  print("".join(out))

## Calculating error
log_likelihood = 0.0
n = 0
for w in words[:3]:
  chs = ["."] + list(w) + ["."]
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    prob = P[ix1, ix2]
    logprob = torch.log(prob)
    log_likelihood += logprob
    n += 1
    print(f"{ch1}, {ch2} : {prob:.4f}, {logprob:.4f}")
print(f"log likelihood : {log_likelihood}")
neg_log_likelihood = -log_likelihood
print(f"neg_log_likelihood : {neg_log_likelihood}")
print(f"{neg_log_likelihood / n}")

"""PART - 2 : USING NEURAL NETWROK TO FIND THE WEIGHTS TO PREDICT THE CORRECT CONSEQUTIVE LETTER """

## DATA PROCESSING AND FORMATTING OF INPUT AND TARGET VALUE
xs, ys =[], []
for w in words:
  chs = ["."] + list(w) + ["."]
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    xs.append(ix1)
    ys.append(ix2)
xs = torch.tensor(xs)
ys = torch.tensor(ys)
num = xs.nelement()
print("number of examples : ", num)
g = torch.Generator().manual_seed(2147483647)
w = torch.randn((27, 27), generator = g, requires_grad = True)

## CALCULATING AND UPDATING WEIGHTS TO MINIMIZE NEGATIVE LOG LIKELIHOOD
for k in range(100):
    xenc = F.one_hot(xs, num_classes = 27).float()
    logits = xenc @ w     ## @ is the symbol of matrix multiplication
    counts = logits.exp()
    probs = counts/ counts.sum(1, keepdim = True)
    loss = - probs[torch.arange(num), ys].log().mean() + 0.01 * (w ** 2).mean()
    print(loss.item())
    w.grad = None
    loss.backward()
    w.data -= 50 * w.grad

## MAKING WORDS USING THE BIGRAM (PREDICTING NEXT VALUES BASED ON PREVIOUS ONES)
g = torch.Generator().manual_seed(2147483647)
for i in range(5):
  out = []
  ix = 0
  while True:
    xenc = F.one_hot(torch.tensor([ix]), num_classes = 27).float()
    logits = xenc @ w
    counts = logits.exp()
    p = counts/ counts.sum(1, keepdim = True)
    ix = torch.multinomial(p, num_samples = 1, replacement = True, generator = g).item()
    out.append(itos[ix])
    if ix == 0:
      break
  print("".join(out))