
# Q&A: Customizing Pre-trained LLMs

This file contains questions and answers related to the lesson on fine-tuning Large Language Models.

---

**1. What is the main difference between pre-training and fine-tuning?**

*   **Answer:** Pre-training is the initial, resource-intensive process where a model is trained on a massive, general dataset to learn language fundamentals. Fine-tuning is the subsequent, much shorter process of continuing that training on a smaller, task-specific dataset to adapt the model for a particular use case.

---

**2. Why is a custom dataset necessary for fine-tuning?**

*   **Answer:** A custom dataset provides the specific knowledge and examples the model needs to learn the desired task. The model adapts its parameters to excel at the patterns and information present in this dataset, making it a specialist in that domain.

---

**3. What is a "downstream task"? Provide an example.**

*   **Answer:** A downstream task is the specific application you want the model to perform after it has been fine-tuned. Examples include sentiment analysis of customer reviews, summarizing legal documents, generating Python code, or answering questions about a specific company's knowledge base.

---

**4. Explain the role of the learning rate in fine-tuning. What might happen if the learning rate is too high or too low?**

*   **Answer:** The learning rate controls how much the model's weights are adjusted during each step of training.
    *   If the learning rate is **too high**, the model may update its weights too aggressively, failing to converge on the best solution (overshooting the target).
    *   If the learning rate is **too low**, training will be very slow, and the model might get stuck in a suboptimal solution without ever reaching its full potential.

---

**5. What are the advantages of using a parameter-efficient fine-tuning (PEFT) method like LoRA compared to full fine-tuning?**

*   **Answer:** PEFT methods offer several key advantages:
    *   **Reduced Computational Cost:** They require significantly less GPU memory and storage because you are only training a small fraction of the parameters.
    *   **Faster Training:** With fewer parameters to update, training is much faster.
    *   **Portability:** The resulting fine-tuned model is much smaller, as you only need to save the small set of trained parameters, not a full copy of the model.
    *   **Mitigates Catastrophic Forgetting:** By keeping the original model weights frozen, PEFT helps the model retain its powerful general capabilities while still adapting to the new task.

---

**6. How do you evaluate the performance of a fine-tuned model?**

*   **Answer:** You evaluate a fine-tuned model by testing its performance on a held-out "test set"—data that it has never seen during training or validation. You use specific metrics relevant to the task, such as accuracy for classification, ROUGE scores for summarization, or F1-score for imbalanced datasets.

---

**7. What is tokenization, and why is it important?**

*   **Answer:** Tokenization is the process of breaking down raw text into smaller units (tokens), which can be words, subwords, or characters, and then converting these tokens into numerical IDs. It is important because models can only process numerical data, not raw text. Using the correct tokenizer for a given model is crucial for it to understand the input correctly.

---

**8. Can you fine-tune a model for a task it wasn't originally pre-trained for? Explain.**

*   **Answer:** Yes, to a large extent. The pre-training process gives the model a broad understanding of language structure and reasoning. This foundational knowledge is transferable. For example, a model pre-trained on a general text corpus like Wikipedia can be fine-tuned for a specialized task like medical text classification, even if it saw very little medical text during pre-training.

---

**9. What are some of the challenges you might encounter when preparing a dataset for fine-tuning?**

*   **Answer:** Common challenges include:
    *   **Data Scarcity:** Not having enough high-quality data for your specific task.
    *   **Data Quality:** The data may be noisy, contain errors, or have inconsistent labeling.
    *   **Data Bias:** The dataset may contain inherent biases that the model will learn and replicate.
    *   **Formatting:** Ensuring the data is in the exact input/output format that the model expects.

---

**10. After fine-tuning, how can you use your custom model to make predictions on new, unseen data?**

*   **Answer:** Once the fine-tuned model is saved, you load its new weights (along with the base model architecture) into your application. You then pass new, unseen data through the model's tokenizer and feed the resulting tokens to the model to get a prediction. This process is known as "inference."
