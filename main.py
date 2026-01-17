from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

sentiment_analyzer = pipeline("sentiment-analysis", model="blanchefort/rubert-base-cased-sentiment")

tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")

app = Flask(__name__)

def generate_recommendation(mood):
    prompt = f"Посоветуй один популярный фильм для человека с настроением {mood}"

    inputs = tokenizer(prompt, return_tensors="pt")
    output = model.generate(
        **inputs,
        max_length=70,
        do_sample=True,
        top_p=0.9,
        temperature=0.9
    )
    text = tokenizer.decode(output[0], skip_special_tokens=True)
    return text[len(prompt):]  

@app.route("/", methods=["GET","POST"])
def index():
    recommendation = ""
    user_text = ""

    if request.method == "POST":
        user_text = request.form["message"]

        result = sentiment_analyzer(user_text)[0]
        label = result["label"]

        if label == "POSITIVE":
            mood = "хорошее"
        elif label == "NEGATIVE":
            mood = "плохое"
        else:
            mood = "нейтральное"

        ai_text = generate_recommendation(mood)
        recommendation = f"Настроение {mood} Рекоммендация {ai_text}"
        
    return render_template("index.html", recommendation=recommendation, user_text=user_text)    
    

if __name__ == "__main__":
    app.run(debug=True)

