# makemore
Predicts next character based on last character
<br>
This project "makemore" focuses on making a model that predicts next character in a word from it's previous values to make new words. 
<br>
It is trained on a dataset of about 23000 names taken from google. 
<br>
It performs the task in two different way. 
<br>
<ol>
<li> Counting all cases that occur for every bigram we make in the dataset and then converting it into probability to guess the next most likely character.
<li> A neural network initialised with randoms weights that learns and updates using gradient descent in order to minimmize the loss.
</ol>
<br>