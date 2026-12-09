from src.application.conversational_pipeline import ConversationalPipeline

pipeline = ConversationalPipeline()
result = pipeline.answer_question("3andi barcha revision w ma na3refch kifech nbda")

print("Intent :", result["intent"])
print("Emotion :", result["emotion"])
print("Docs retrouvés :", len(result["retrieved_documents"]))
print("Réponse :", result["response"])