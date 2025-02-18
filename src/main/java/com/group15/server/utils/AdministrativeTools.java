package com.group15.server.utils;

import java.io.IOException;
import java.util.Scanner;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import com.group15.server.socket.ServerToClientSocket;
import com.group15.server.spam.SpamClassifier;
import com.group15.server.utils.commands.SendMessage;
import com.group15.server.utils.logger.Log;

public class AdministrativeTools {
    
    private AdministrativeTools(){
    }

    static private AdministrativeTools instance;

    static private AdministrativeTools Instance(){
        if(instance == null){
            instance = new AdministrativeTools();
        }
        return instance;
    }

    private ExecutorService executor = Executors.newSingleThreadExecutor();

    static public void listenForConsoleCommands(){
        Instance().executor.submit(Instance()::processConsoleCommands);
    }

    private volatile boolean runScanner = true;
    
    static public void disableConsoleScanning(){
        Instance().runScanner = false;
    }

    private void processConsoleCommands(){
        Scanner scanner = new Scanner(System.in);
        Log.info("Started processing of console commands.");
        while (runScanner) {
            if (scanner.hasNextLine()) {
                String input = scanner.nextLine();
                if(input.startsWith("/")){ // is a valid comand
                    AvailableConsoleCommands.processCommand(input);
                }       
            }
            try{
                Thread.sleep(100); // Don;t poll constantly
            } catch (InterruptedException e){
                Log.error("Thread interrupted while waiting for console command scanner timeout : " + e.getMessage());
                scanner.close();
            }
        }
        scanner.close();
    }

    private enum AvailableConsoleCommands{
        SEND_MESSAGE("/message (\\S+) (.+)"){
            private SendMessage command = new SendMessage() {
                @Override
                public void send(String recipient, String message) {
                    try{
                        ServerToClientSocket.sendMessageToUser(recipient, message);
                    } catch (IOException e){
                        Log.error("Error sending message to user : " + recipient + " : " + e.getMessage());
                    }
                }
            };

            @Override
            public void execute(String... args) {
                if(args.length < 2){
                    System.out.println("Usage: /message <recipient> <message>");
                }
                command.send((String)args[0], (String)args[1]);
            }            
        },
        PING_CLASSIFIER("/pingClassifier"){
            @Override
            public void execute(String... args) {
                SpamClassifier.ping();
            }
        };

        private final Pattern pattern;

        private AvailableConsoleCommands(String regex){
            this.pattern = Pattern.compile(regex);
        }

        abstract public void execute(String... args);

        public static void processCommand(String input) {
            for (AvailableConsoleCommands command : values()) {
                Matcher matcher = command.pattern.matcher(input);
                if (matcher.matches()) {
                    String[] args = new String[matcher.groupCount()];
                    for (int i = 0; i < args.length; i++) {
                        args[i] = matcher.group(i + 1);
                    }
                    command.execute(args);
                    return;
                }
            }
            System.out.println("Unknown command: " + input);
        }
        
    }
}
