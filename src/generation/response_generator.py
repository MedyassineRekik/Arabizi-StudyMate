
"""
Arabizi StudyMate - Response Generation
Version 0: Template-based generation.
"""

# Base responses according to predicted intent
INTENT_RESPONSES = {

    "study_tips": (
        "Bech ta9ra b tari9a efficace, "
        "jarreb a9ra 25 minutes w a3mel pause 5 minutes. "
        "Ba3ed, a3mel recap sghir lelli 9ritou."
    ),

    "study_planning": (
        "Nans7ek ta9sem les cours mte3ek "
        "3la des tâches sghar. "
        "Ebda belli 3andou akther priorité, "
        "w 7ot wa9t spécifique lkol tâche."
    ),

    "motivation": (
        "Matest7a9ech ta3mel kol chay fi nhar wa7ed. "
        "Ebda b étape sghira, "
        "w kol progrès ya3tik motivation bech tkamel."
    ),

    "exam_stress": (
        "7awel ta9sem revision 3la des parties sghar. "
        "Khouth pause, tnafas b chwaya, "
        "rakkez 3al les points les plus importants."
    )
}


# Emotional adaptations
EMOTION_MESSAGES = {

    "neutral": (
        "Haya ne5dmou étape par étape."
    ),

    "happy": (
        "Bravo ! 7afedh 3al énergie hedhi."
    ),

    "sad": (
        "Ma t9ala9ch, khoudh wa9tek. "
        "Mouch lezem tkamel kol chay taw."
    ),

    "stressed": (
        "tnafas b chwaya, w ma t7awelch taamel "
        "kol chay fard wa9t."
    )
}


# Intent to response strategy mapping
RESPONSE_STRATEGIES = {
    "study_tips": "give_study_method",
    "study_planning": "create_simple_plan",
    "motivation": "give_encouragement",
    "exam_stress": "give_stress_advice"
}


def generate_response(intent, emotion):
    """
    Generate a response using the predicted intent and emotion.

    Args:
        intent (str): Predicted intent.
        emotion (str): Predicted emotion.

    Returns:
        dict: Strategy and generated response.
    """

    if intent not in INTENT_RESPONSES:
        return {
            "intent": intent,
            "emotion": emotion,
            "strategy": "fallback",
            "response": (
                "Najem twadha7li akther chnowa "
                "t7eb ta3ref wala ta3mel ?"
            )
        }

    if emotion not in EMOTION_MESSAGES:
        emotion = "neutral"

    strategy = RESPONSE_STRATEGIES[intent]

    emotional_message = EMOTION_MESSAGES[emotion]
    main_response = INTENT_RESPONSES[intent]

    response = f"{emotional_message} {main_response}"

    return {
        "intent": intent,
        "emotion": emotion,
        "strategy": strategy,
        "response": response
    }
