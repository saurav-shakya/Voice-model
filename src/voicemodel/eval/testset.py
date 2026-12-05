"""The benchmark sentences: ten each for the four kinds of input the model must handle."""

from __future__ import annotations

SENTENCES: dict[str, list[str]] = {
    "hi": [
        "नमस्ते, आप कैसे हैं? मुझे आपसे मिलकर बहुत खुशी हुई।",
        "आज मौसम बहुत सुहावना है, चलो कहीं घूमने चलते हैं।",
        "कृपया अपना नाम और फ़ोन नंबर बताइए, ताकि हम आपसे संपर्क कर सकें।",
        "भारत एक विशाल देश है, जहाँ अनेक भाषाएँ बोली जाती हैं।",
        "आपका ऑर्डर कल शाम तक आपके घर पहुँच जाएगा।",
        "क्या आप मुझे रेलवे स्टेशन का रास्ता बता सकते हैं?",
        "इस महीने बिजली का बिल दो हज़ार पाँच सौ रुपये आया है।",
        "मेहनत करने वालों की कभी हार नहीं होती।",
        "डॉक्टर ने कहा है कि रोज़ सुबह आधा घंटा टहलना चाहिए।",
        "बच्चों को कहानियाँ सुनना बहुत पसंद होता है।",
    ],
    "hinglish_roman": [
        "kal subah meeting hai, please time pe aa jana.",
        "mujhe lagta hai ki yeh plan kaafi accha hai, lekin budget thoda zyada hai.",
        "aapka order confirm ho gaya hai, delivery do din mein ho jayegi.",
        "bhai, weekend pe movie dekhne chalein kya?",
        "main abhi office mein hoon, thodi der mein call karta hoon.",
        "kya aap mujhe apna email address bhej sakte hain?",
        "is app ko download karna bahut easy hai, bas link pe click karo.",
        "aaj traffic bahut zyada tha, isliye main late ho gaya.",
        "payment successful hai, aapko ek confirmation message mil jayega.",
        "yaar, yeh phone ka camera bahut hi amazing hai.",
    ],
    "hinglish_mixed": [
        "कल सुबह दस बजे meeting है, please time पर आ जाना।",
        "मैंने अपना laptop repair के लिए service center में दिया है।",
        "आपका account successfully verify हो गया है।",
        "इस weekend हम लोग road trip पर जा रहे हैं।",
        "मुझे यह design बहुत पसंद आया, लेकिन colour थोड़ा change कर दो।",
        "Doctor ने कहा है कि daily exercise करना ज़रूरी है।",
        "क्या आप अपनी location share कर सकते हैं?",
        "Flight दो घंटे delay हो गई है, इसलिए हम late पहुँचेंगे।",
        "Online payment करने के लिए यह code scan कीजिए।",
        "मेरा phone charge नहीं हो रहा, charger ख़राब हो गया है।",
    ],
    "en_in": [
        "Good morning, thank you for calling. How may I help you today?",
        "Your order has been shipped and will reach you by Friday evening.",
        "The total amount is one lakh twenty five thousand rupees.",
        "Please share your registered mobile number to continue.",
        "The train to Mumbai will depart from platform number four.",
        "We are planning to launch the new product next month.",
        "Kindly do the needful and revert at the earliest.",
        "India is a diverse country with many languages and cultures.",
        "Can you please repeat that slowly? I did not understand.",
        "The meeting has been rescheduled to three thirty in the afternoon.",
    ],
}


def items() -> list[dict]:
    """Flat list of ``{"id", "bucket", "text"}``."""
    return [{"id": f"{bucket}_{i:02d}", "bucket": bucket, "text": text}
            for bucket, texts in SENTENCES.items() for i, text in enumerate(texts)]
