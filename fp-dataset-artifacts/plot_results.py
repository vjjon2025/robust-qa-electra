import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.special import softmax
import evaluate  # new HF evaluation library

# The project outline and design is  my own but edited the code with help from ChatGPT-4 and co-pilot
# The code in this file was debugged with ChatGPT-4 to fix runtime errors 
# during training with TFIDF bias model some comments and code snips were prompted by co-pilot/GPT


def compute_and_plot_confidence_histogram(
        right_ans_conf,
        wrong_ans_conf,
        output_dir="plots"
    ):
    """
    Computes confidence scores for QA predictions, separates correct and wrong predictions,
    saves bin counts, plots histogram, and optionally computes EM/F1 metrics using `evaluate`.
    """

    if len(right_ans_conf) > 5000:
        y_max = 3000
    elif len(right_ans_conf) > 1750:
        y_max = 600
    else:
        y_max = 450
    os.makedirs(output_dir, exist_ok=True)


    print(f"Total correct answers: {len(right_ans_conf)}")
    print(f"Total wrong answers: {len(wrong_ans_conf)}")

    # ---- Save bin counts ----
    bins = np.linspace(0.0, 1.0, 11)
    right_counts, _ = np.histogram(right_ans_conf, bins=bins)
    wrong_counts, _ = np.histogram(wrong_ans_conf, bins=bins)

    output_file = os.path.join(output_dir, "bincounts.txt")
    with open(output_file, "w") as f:
        f.write("\nBEGIN:===bincounts (10 bins from 0.0 to 1.0) ===\n")
        for i in range(len(bins) - 1):
            f.write(f"Bin {i+1:02d}  [{bins[i]:.2f} {bins[i+1]:.2f}]:  "
                    f"right={right_counts[i]},  wrong={wrong_counts[i]}\n")
        f.write("END:===bincounts (10 bins from 0.0 to 1.0) ===\n")

    print(f"Saved bin counts to {output_file}")
    for i in range(len(bins) - 1):
        print(f"Bin {i+1:02d}  [{bins[i]:.2f}  {bins[i+1]:.2f}]: "
              f"right={right_counts[i]}, wrong={wrong_counts[i]}")

    # ---- Plot histogram ----
    plt.figure(figsize=(10, 6))
    plt.hist(right_ans_conf, bins=bins, alpha=0.6, label="correct", color="green")
    plt.hist(wrong_ans_conf, bins=bins, alpha=0.6, label="wrong", color="red")
    plt.xlabel("Confidence (Start_prob x End_prob)")
    plt.ylabel("Num of Questions")
    plt.title("Confidence Histogram for ELECTRA-small on Eval Set")
    plt.legend()
    plt.grid(True)
    #fix Y-axis range (identical across runs) ----
    plt.ylim(0, y_max) #########
    output_path = os.path.join(output_dir, "confidence_histogram.jpg")
    plt.savefig(output_path, format="jpg", dpi=300)
    plt.close()
    print(f"Saved confidence histogram to {output_path}")
