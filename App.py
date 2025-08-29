from flask import Flask, render_template, flash, request, session,send_file
from flask import render_template, redirect, url_for, request
import warnings
import datetime




app = Flask(__name__)
app.config['DEBUG']
app.config['SECRET_KEY'] = '7d441f27d441f27567d441f2b6176a'

@app.route("/")
def homepage():

    return render_template('index.html')





@app.route("/Test")
def Test():
    return render_template('Test.html')




@app.route("/train", methods=['GET', 'POST'])
def train():
    if request.method == 'POST':
        import neural_network as new



        return render_template('Tranning.html')





@app.route("/testimage", methods=['GET', 'POST'])
def testimage():
    if request.method == 'POST':


        file = request.files['fileupload']
        file.save('static/Out/'+file.filename)



        live_prediction = LivePredictions(file='static/Out/'+file.filename)
        live_prediction.loaded_model.summary()
        live_prediction.make_predictions()
        res = session["out"]

        gry =''

        if(res=="neutral"):
            gry ='static/emoji/Neutral.png'
        elif(res=="calm"):
            gry ='static/emoji/calm.png'
        elif (res == "happy"):
            gry = 'static/emoji/Happy.png'
        elif (res == "sad"):
            gry = 'static/emoji/Sad.png'
        elif (res == "angry"):
            gry = 'static/emoji/Angry.png'
        elif (res == "fearful"):
            gry = 'static/emoji/fearful.jpg'
        elif (res == "disgust"):
            gry = 'static/emoji/disgust.jpg'
        else:
            gry = 'static/emoji/surprised.jpg'






        return render_template('Test.html', result=res,gry=gry)















import keras
import librosa
import numpy as np

from config import EXAMPLES_PATH
from config import MODEL_DIR_PATH
class LivePredictions:
    """
    Main class of the application.
    """

    def __init__(self, file):
        """
        Init method is used to initialize the main parameters.
        """
        self.file = file
        self.path = MODEL_DIR_PATH + 'Emotion_Voice_Detection_Model.h5'
        self.loaded_model = keras.models.load_model(self.path)

    def make_predictions(self):
        """
        Method to process the files and create your features.
        """
        data, sampling_rate = librosa.load(self.file)
        mfccs = np.mean(librosa.feature.mfcc(y=data, sr=sampling_rate, n_mfcc=40).T, axis=0)
        x = np.expand_dims(mfccs, axis=2)
        x = np.expand_dims(x, axis=0)
        predictions = self.loaded_model.predict_classes(x)
        print("Prediction is", " ", self.convert_class_to_emotion(predictions))

        session["out"] = self.convert_class_to_emotion(predictions)

    @staticmethod
    def convert_class_to_emotion(pred):
        """
        Method to convert the predictions (int) into human readable strings.
        """

        label_conversion = {'0': 'neutral',
                            '1': 'calm',
                            '2': 'happy',
                            '3': 'sad',
                            '4': 'angry',
                            '5': 'fearful',
                            '6': 'disgust',
                            '7': 'surprised'}

        for key, value in label_conversion.items():
            if int(key) == pred:
                label = value
        return label




def sendmsg(targetno,message):
    import requests
    requests.post("http://smsserver9.creativepoint.in/api.php?username=fantasy&password=596692&to=" + targetno + "&from=FSSMSS&message=Dear user  your msg is " + message + " Sent By FSMSG FSSMSS&PEID=1501563800000030506&templateid=1507162882948811640")











if __name__ == '__main__':
    app.run(debug=True, use_reloader=True)