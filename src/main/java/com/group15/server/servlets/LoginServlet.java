package com.group15.server.servlets;

import java.io.IOException;
import java.util.Date;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;

import com.auth0.jwt.JWT;
import com.auth0.jwt.algorithms.Algorithm;
import com.group15.server.operations.OperationManager;
import com.group15.server.utils.JWTSecretKey;
import com.group15.server.utils.logger.Log;

import jakarta.servlet.ServletException;
import jakarta.servlet.http.HttpServlet;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;

public class LoginServlet extends HttpServlet {
    private static final String JWT_SECRET_KEY = JWTSecretKey.get();
    private static final long EXPIRATION_TIME = 1000 * 60 * 30; // JWT expiration time

    private String dummyUsername = "admin";
    private String dummyPassword = "admin";

    @Override
    protected void doPost(HttpServletRequest req, HttpServletResponse resp) throws ServletException, IOException {
            Log.info("New login request received...");
            String username = req.getParameter("username");
            Log.debug("Request username : " + username);
            String password = req.getParameter("password");
            Log.debug("Request password : " + password);

            Future<Boolean> checkCredentials = OperationManager.submitCallable(() -> {
                return username.equals(dummyUsername) && password.equals(dummyPassword);
            });
            boolean result = false;
            try{
                result = checkCredentials.get();
            } catch (InterruptedException e){
                
            } catch (ExecutionException e){

            }

            if (result) { // TODO replace with actual validation
                String token;
                try {
                    token = JWT.create()
                            .withSubject(username)
                            .withExpiresAt(new Date(System.currentTimeMillis() + EXPIRATION_TIME))
                            .sign(Algorithm.HMAC256(JWT_SECRET_KEY));
                } catch (IllegalArgumentException e) {
                    resp.setStatus(HttpServletResponse.SC_UNAUTHORIZED);
                    resp.getWriter().write("{\"error\":\"Failed to initiate login session server-side\"}");
                    Log.error("Illegal argument exception when creating JWT token : " + e.getMessage());
                    return;
                }
                resp.setContentType("application/json");
                resp.getWriter().write("{\"token\":\"" + token + "\"}");
                Log.info("Login request processed successfully. Generated token : " + token);
            } else {
                resp.setStatus(HttpServletResponse.SC_UNAUTHORIZED);
                resp.getWriter().write("{\"error\":\"Invalid credentials\"}");
                Log.info("Login request refused : Invalid Credentials");
            }

    }
}
