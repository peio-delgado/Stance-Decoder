# equal FAVOR and AGAINST
# from both other targets, not just one
# high confidence predictions, not ambiguous tweets

def sample_balanced_examples(training_biden, training_bernie, k):
    per_target_per_class = k // 4  # e.g. k=8 → 2 from each target/class combo
    examples = []
    for data in [training_biden, training_bernie]:
        for stance in ["FAVOR", "AGAINST"]:
            subset = data[data["Stance"] == stance]
            examples.append(subset.sample(per_target_per_class, random_state=42))
    return pd.concat(examples)
