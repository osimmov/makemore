# Dinosaur Name Generator

A character-level **bigram model** that learns from a list of dinosaur names and generates new, plausible-sounding dinosaur names.

## How It Works

The model treats each name as a sequence of characters. It learns the probability of each character following another (e.g. how often `"a"` follows `"s"`, or `"."` follows the last letter of a name). A special **`.`** token marks the start and end of each name.

1. **Training**: The script reads all names from `dinos.txt`, counts every pair of consecutive characters (bigrams), and converts counts to probabilities with Laplace smoothing (`N + 1`).
2. **Sampling**: To generate a new name, it starts at `.`, then repeatedly samples the next character from the bigram distribution until it hits `.` again.
3. **Evaluation**: The script reports the average **negative log-likelihood** (cross-entropy) on the training set, which measures how well the model fits the data.

## Requirements

- Python 3
- [PyTorch](https://pytorch.org/)

## Usage

```bash
python dino.py
```

This will:

- Train the bigram model on `dinos.txt`
- Print 10 newly generated dinosaur names
- Print the cross-entropy on the training data

## Project Structure

| File        | Description                                       |
| ----------- | ------------------------------------------------- |
| `dino.py`   | Bigram model implementation and name generation   |
| `dinos.txt` | List of dinosaur names used for training (~1500+) |

## Example Output

```
***********Dinosaur Names
anusurovtis
mabiaus
ximusan
...
***********Evaluation
Cross Entropy: 2.1445
```

Names are random samples, so each run can produce different results (the script uses a fixed seed `42` for reproducibility).
