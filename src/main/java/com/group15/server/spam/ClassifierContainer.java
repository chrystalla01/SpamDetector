package com.group15.server.spam;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.util.Arrays;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.Lock;
import java.util.concurrent.locks.ReentrantLock;

import com.group15.server.Launch;
import com.group15.server.common.Email;
import com.group15.server.operations.common.AbstractOperation;
import com.group15.server.utils.logger.Log;

public class ClassifierContainer extends AbstractOperation<Boolean>
        implements Comparable<ClassifierContainer> {

    private final int instanceID; // ID of the python detector this adapter connects to, and the port number for
                                  // the connection
    private Process pythonDetectorProcess;
    private boolean processingClassificationRequest = false;
    private BufferedReader processOutput;
    private BufferedWriter processInput;
    private final BlockingQueue<String> responseQueue = new LinkedBlockingQueue<>();

    protected ClassifierContainer(int instance) {
        this.instanceID = instance;
        pythonDetectorProcess = openProcess();
    }

    public boolean processingRequest() {
        return processingClassificationRequest;
    }

    /**
     * Blocking operation which return whether an inputted email is classified as
     * spam or not
     * 
     * @param email
     * @return {@code true} if an email is deemed as spam and {@false} if not
     */
    public boolean submitForDetection(Email email) {
        if (isClosing()) {
            Log.debug("SpamDetectorAdapter " + instanceID + " is closing, no job submitted.");
            return false;
        }
        processingClassificationRequest = true;
        try {
            // Send email content to Python process
            writeToProcess("/classify", email.toString());

            String result = responseQueue.poll(5, TimeUnit.SECONDS); // Wait for response (blocking caller thread)
            processingClassificationRequest = false;
            if (result == null) {
                Log.debug("Result null from python");
            }
            return result != null && Boolean.parseBoolean(result);
        } catch (InterruptedException e) {
            Log.error("Interrupted while waiting for spam detection response.");
            processingClassificationRequest = false;
            return false;
        }
    }

    private Process openProcess() {
        Process process;
        try {
            ProcessBuilder builder;
            if (System.getProperty("os.name").toLowerCase().contains("win")) {
                builder = new ProcessBuilder("python", "ClassifierWrapper.py"); // TODO add windows handling
            } else {
                builder = new ProcessBuilder("python3",
                        Launch.class.getClassLoader().getResource("ClassifierAdapter.py").getPath());
                // TODO this will probably need to be changed to unpack the python files from
                // the jar to the working directory once launching the compiler jar
            }
            builder.redirectErrorStream(true); // Redirects error stream from separate stream into process output
            process = builder.start();
            processInput = new BufferedWriter(new OutputStreamWriter(process.getOutputStream()));
            processOutput = new BufferedReader(new InputStreamReader(process.getInputStream()));
            Log.info("Started new python process with ID " + this.instanceID); 
            return process;
        } catch (IOException e) {
            e.printStackTrace(); // TODO
            return null;
        }
    }

    /**
     * Deamon to continuisly listen for stdin input from the python process this contai
     */
    private void listenForStdin(){
        try {
            String line;
            while (!isClosing()) {
                line = processOutput.readLine();
                //Log.debug("Received line from python ID " + this.instanceID + " : " + line);
                // Parse input
                switch (line.trim()) {
                    case null -> {
                        // do nothing
                    }
                    case String s when s.toLowerCase().equals("/result true") -> {
                        responseQueue.put(line);
                    }
                    case String s when s.toLowerCase().equals("/result false") -> {
                        responseQueue.put(line);
                    }
                    case String s when s.startsWith("/info ") -> {
                        Log.info("[Python]" + line.substring(5));
                    }
                    case String s when s.startsWith("/debug ") -> {
                        Log.debug("[Python]" + line.substring(6));
                    }
                    case String s when s.startsWith("/warn ") -> {
                        Log.warn("[Python]" + line.substring(5));
                    }
                    case String s when s.startsWith("/error ") -> {
                        Log.error("[Python]" + line.substring(6));
                    }
                    case String s when s.startsWith("/pong") -> {
                        Log.info("Pong received!");
                    }
                    default -> {
                        Log.warn("Received unhandled input from python ID" + this.instanceID + " : " + line);
                    }
                }

            }
        } catch (IOException | InterruptedException e) {
            Log.error("Error reading from Python stream : " + e.getMessage());
        }
    }

    @Override
    public Boolean call() throws Exception {
        listenForStdin();
        return true;
    }

    private Lock lock = new ReentrantLock();

    @Override
    public void cleanClose() {
        markAsClosing();
        lock.lock();
        try {
            while (true) {
                if (this.pythonDetectorProcess != null && this.pythonDetectorProcess.isAlive()
                        && !this.processingClassificationRequest) {
                    this.pythonDetectorProcess.destroy();
                    break;
                } else {
                    try {
                        Thread.sleep(100);
                    } catch (InterruptedException e) {
                        Log.error("Thread interrupted while waiting for SpamDetectorAdapter " + this.instanceID
                                + " to close.");
                    }
                }
            }
        } finally {
            lock.unlock();
        }
    }

    @Override
    public int compareTo(ClassifierContainer other) {
        return Boolean.compare(this.processingRequest(), other.processingRequest());
    }

    /**
     * Method to ping python process to see if its reading the output stream correctly
     */
    public void ping(){
        writeToProcess("/ping");    
    }

    private void writeToProcess(String command, String... args){
        StringBuilder bob = new StringBuilder();
        if(args != null){
            bob.append(command);
            for(String arg : args){
                bob.append(" ").append(arg);
            }
        } 
        else{
            bob.append(command);
        }
        try {
            processInput.write(bob.toString());
            processInput.newLine();
            processInput.flush();
        } catch (IOException e) {
            Log.error("IOException while trying to submit email to classifier process : " + e.getMessage());
        }
    }
}
