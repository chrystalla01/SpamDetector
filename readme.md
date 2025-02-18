# Server

Currently it has this functionality:
- launch class "Launch" to launch server. Console logging enabled for now
- you can send a login post request to "http://localhost:7865/login" (Default credentials : username = admin; password = admin)
- upon successful request you should receive a websocket connection token
- to connect via websocket, connect to "ws://localhost:7865/ws/{token}" with header "token = {token}"
- you can communicate with server by sending messages through the websocket
- you can send messages from server to connected client by entering `/message <recipient> <message>`in the console. The default use for example would be `/message admin Hello there!`
- Example jobs are scheduled to the operations queue when receving and sending these messages. The operations queue is accessed through the OperationManager class and is used to submit operations to be done, like reading the database or confirming user credentials
- Rounrobin scheduling for job queues of each connected user is currently implemented, and write and read operations acquire the necessary locks so that reads can happen concurrently, while writes only happen one at a time and only after all executing reads have finished
- SpamClassifier class can be used to submit emails for classification, which then communicates with one of many spawned python processes (managed by the ClassifierContainer) to see if an email is spam. The process communication works, you can test this with `/pingClassifier` in the console and python processes should respond (Starting processes works for unix now, still need to build a command for windows too)
