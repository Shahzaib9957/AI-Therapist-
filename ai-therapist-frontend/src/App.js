// App.js
import React, { useState, useEffect, useRef } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [message, setMessage] = useState("");
  const [chat, setChat] = useState([
    { sender: "Therapist Bot", text: "🧠 Hello! Tell me how you're feeling today." }
  ]);
  const [showSurveyButton, setShowSurveyButton] = useState(false);
  const [surveyMode, setSurveyMode] = useState(false);
  const [surveyStep, setSurveyStep] = useState(0);
  const [surveyAnswers, setSurveyAnswers] = useState([]);
  const [botTyping, setBotTyping] = useState(false);

  const chatEndRef = useRef(null);

  const surveyQuestions = [
    "🛌 How is your sleep quality? (1 =  Excellent - 5 = Poor)",
    "🍽️ How is your appetite? (1 = Very Good - 5 =  Very Poor)",
    "📚 How motivated do you feel daily? (1 =  Very motivated - 5 =  Not at all)",
    "🧠 How often do you feel overwhelmed? (1 = Always - 5 = Never)",
    "❤️ Do you feel emotionally supported? (1 =  Fully supported - 5 =  Not at all)"
  ];

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chat]);

  const sendMessage = async () => {
    if (!message.trim()) return;

    const userMessage = { sender: "You", text: message };
    setChat((prev) => [...prev, userMessage]);
    setMessage("");

    try {
      const res = await axios.post("http://127.0.0.1:5000/predict", { message });
      const { emotion, response } = res.data;

      setBotTyping(true);
      setTimeout(() => {
        const botReply = {
          sender: "Therapist Bot",
          text: `${response} (🧠 Emotion: ${emotion})`,
        };
        setChat((prev) => [...prev, botReply]);
        setBotTyping(false);

        if (["anger", "fear", "sadness"].includes(emotion.toLowerCase())) {
          setShowSurveyButton(true);
        }
      }, 1000);
    } catch (err) {
      setChat((prev) => [
        ...prev,
        { sender: "Error", text: "❌ Failed to get response from server." },
      ]);
    }
  };

  const startSurvey = () => {
    setSurveyMode(true);
    setShowSurveyButton(false);
    setChat((prev) => [
      ...prev,
      { sender: "Therapist Bot", text: "🧠 Let's begin your mental health check-in!" },
      {
        sender: "Therapist Bot",
        text: `🧠 Question 1 of ${surveyQuestions.length}: ${surveyQuestions[0]}`,
      },
    ]);
  };

  const handleSurveyAnswer = async () => {
    const val = parseInt(message.trim());
    if (!val || val < 1 || val > 5) {
      setChat((prev) => [
        ...prev,
        { sender: "Therapist Bot", text: "⚠️ Please answer with a number between 1 and 5." },
      ]);
      return;
    }

    const userMessage = { sender: "You", text: message };
    setChat((prev) => [...prev, userMessage]);
    setMessage("");

    const newStep = surveyStep + 1;
    setSurveyAnswers((prev) => [...prev, val]);
    setSurveyStep(newStep);

    if (newStep < surveyQuestions.length) {
      setChat((prev) => [
        ...prev,
        {
          sender: "Therapist Bot",
          text: `🧠 Question ${newStep + 1} of ${surveyQuestions.length}: ${surveyQuestions[newStep]}`,
        },
      ]);
    } else {
      try {
        const res = await axios.post("http://127.0.0.1:5000/survey-qna", {
          answers: [...surveyAnswers, val],
        });

        const finalMessage = {
          sender: "Therapist Bot",
          text: `🧠 Based on your answers, it seems you're experiencing *${res.data.condition}*.
💡 Advice: ${res.data.recommendation}`,
        };

        setChat((prev) => [...prev, finalMessage]);
        setSurveyMode(false);
        setSurveyStep(0);
        setSurveyAnswers([]);
      } catch (err) {
        setChat((prev) => [
          ...prev,
          { sender: "Therapist Bot", text: "❌ Failed to analyze mental health." },
        ]);
      }
    }
  };

  const handleInput = (e) => setMessage(e.target.value);
  const handleKeyPress = (e) => {
    if (e.key === "Enter") {
      if (surveyMode) handleSurveyAnswer();
      else sendMessage();
    }
  };

  const handleSend = () => {
    if (surveyMode) handleSurveyAnswer();
    else sendMessage();
  };

  return (
    <div className="App">
      <h2>🧠 AI Therapist</h2>

      <div className="chat-box">
        {chat.map((msg, idx) => (
          <div key={idx} className={`message ${msg.sender === "You" ? "user" : "bot"}`}>
            <span className={`avatar ${msg.sender === "You" ? "user-avatar" : "bot-avatar"}`}>
              {msg.sender === "You" ? "🧍" : "🤖"}
            </span>
            <div className="text">
              <strong>{msg.sender}:</strong> {msg.text}
            </div>
          </div>
        ))}

        {botTyping && (
          <div className="message bot">
            <span className="avatar bot-avatar">🤖</span>
            <div className="text typing">
              Typing<span className="dot">.</span><span className="dot">.</span><span className="dot">.</span>
            </div>
          </div>
        )}

        <div ref={chatEndRef}></div>
      </div>

      {showSurveyButton && !surveyMode && (
        <button className="survey-btn" onClick={startSurvey}>
          📋 Take Mental Health Survey
        </button>
      )}

      <div className="input-area">
        <input
          type="text"
          value={message}
          placeholder={surveyMode ? "Answer with a number (1–5)..." : "Type your message..."}
          onChange={handleInput}
          onKeyDown={handleKeyPress}
        />
        <button onClick={handleSend}>Send</button>
      </div>
    </div>
  );
}

export default App;
