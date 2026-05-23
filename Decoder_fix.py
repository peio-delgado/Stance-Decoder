favor_id   = tokenizer.encode("FAVOR",   add_special_tokens=False)[0]
against_id = tokenizer.encode("AGAINST", add_special_tokens=False)[0]

logits        = model(**inputs).logits[0, -1, :]
favor_score   = logits[favor_id].item()
against_score = logits[against_id].item()

return "FAVOR" if favor_score > against_score else "AGAINST"
