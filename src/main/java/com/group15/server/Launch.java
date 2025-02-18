package com.group15.server;

import org.eclipse.jetty.server.Server;
import org.eclipse.jetty.servlet.ServletContextHandler;
import org.eclipse.jetty.websocket.jakarta.server.config.JakartaWebSocketServletContainerInitializer;

import com.group15.server.operations.OperationManager;
import com.group15.server.servlets.LoginServlet;
import com.group15.server.socket.ServerToClientSocket;
import com.group15.server.spam.SpamClassifier;
import com.group15.server.utils.AdministrativeTools;
import com.group15.server.utils.logger.Log;

public class Launch {
    public static void main(String[] args){

        // Setup logger
        Log.Init(Log.Type.CONSOLE);
        Log.updateLogLevel("INFO", "DEBUG", "ERROR", "WARN");
        
        // Allow to capture admin console commands
        AdministrativeTools.listenForConsoleCommands();

        // Start operation management (worker pool and resource access manager)
        OperationManager.start();

        // Start Spam classifiers
        SpamClassifier.start();

        Server server = new Server(7865);
        ServletContextHandler context = new ServletContextHandler(ServletContextHandler.SESSIONS);
        context.setContextPath("/");

        context.addServlet(LoginServlet.class, "/login");

        JakartaWebSocketServletContainerInitializer.configure(context, (servletContext, wsContainer) -> {
            wsContainer.addEndpoint(ServerToClientSocket.class);
        });

        server.setHandler(context);
        try{
            server.start();
            server.join();
        } catch (Exception e){
            e.printStackTrace();
        }

    }

}
